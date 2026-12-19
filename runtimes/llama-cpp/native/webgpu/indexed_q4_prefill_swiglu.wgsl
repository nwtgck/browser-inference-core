enable f16;

// Pack four K values per shared entry and place neighboring rows together.

struct MulMatIdParams {
    offset_src0: u32,
    offset_src1: u32,
    offset_dst: u32,

    k: u32,
    m: u32,
    n_expert: u32,
    n_expert_used: u32,
    n_tokens: u32,
    b_ne1: u32,

    stride_01: u32,
    stride_11: u32,
    stride_02: u32,
    stride_12: u32,
    offset_up: u32,
};

@group(0) @binding(0) var<storage, read_write> src0: array<u32>; // [cols, rows, n_expert]
@group(0) @binding(1) var<storage, read_write> src1: array<vec4<f32>>; // [cols / 4, b_ne1, n_tokens]
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;   // [rows, n_expert_used, n_tokens]

@group(0) @binding(3) var<storage, read_write> ids_slot_pos: array<u32>; // [n_expert_used * n_tokens]
@group(0) @binding(4) var<storage, read_write> ids_tiles: array<u32>; // [n_tiles, (expert, first slot, n slots) * n_tiles]

@group(0) @binding(5) var<storage, read_write> src_up: array<u32>;
@group(0) @binding(6) var<uniform> params: MulMatIdParams;


fn word_at(index: u32, projection: u32) -> u32 {
    if (projection == 0u) {
        return src0[index];
    }
    return src_up[index];
}
const ROWS = 64u;
const THREADS = 128u;
const PROJECTION_THREADS = 64u;
const PANEL = 64u;
const PANEL_PACKETS = PANEL / 4u;
const K_BLOCK = 256u;
const WORDS_IN_BLOCK = 36u;

var<workgroup> column_count: u32;
var<workgroup> input_offsets: array<u32, 32u>;
var<workgroup> output_offsets: array<u32, 32u>;
var<workgroup> weights: array<vec4<f16>, 2u * ROWS * PANEL_PACKETS>;
var<workgroup> activations: array<vec4<f16>, 32u * PANEL_PACKETS>;

fn decode_scale_min(header: vec3<u32>, subblock: u32) -> vec2<f32> {
    let shift = 8u * (subblock & 3u);
    let low = header.xy >> vec2<u32>(shift);
    var raw = low & vec2<u32>(63u);
    if (subblock >= 4u) {
        let upper = header.z >> shift;
        raw = ((low >> vec2<u32>(6u)) & vec2<u32>(3u)) * 16u + vec2<u32>(upper & 15u, (upper >> 4u) & 15u);
    }
    return vec2<f32>(raw);
}

fn decode_weights(word: u32, phase: u32, scale_min: vec2<f32>) -> vec4<f16> {
    let values = (vec4<u32>(word) >> (vec4<u32>(0u, 8u, 16u, 24u) + vec4<u32>(phase))) & vec4<u32>(15u);
    return vec4<f16>(scale_min.x * vec4<f32>(values) - vec4<f32>(scale_min.y));
}

fn load_header(base: u32, projection: u32) -> vec3<u32> {
    return vec3<u32>(word_at(base + 1u, projection), word_at(base + 2u, projection), word_at(base + 3u, projection));
}

fn stage_tiles(thread: u32, row_base: u32, bank: u32, columns: u32, k_base: u32) {
    let block = k_base / K_BLOCK;
    let pair = k_base % K_BLOCK / PANEL;
    let projection = thread / PROJECTION_THREADS;
    let panel_base = projection * PANEL_PACKETS * ROWS;
    for (var i = thread % PROJECTION_THREADS; i < ROWS * 8u; i += PROJECTION_THREADS) {
        let row = i / 8u;
        let packet = i % 8u;
        let base = (bank + (row_base + row) * params.stride_01 + block) * WORDS_IN_BLOCK;
        let dm = unpack2x16float(word_at(base, projection));
        let header = load_header(base, projection);
        let code = word_at(base + 4u + 8u * pair + packet, projection);
        // Contiguous rows in each packet let the compute phase share a bank-
        // friendly row run across neighboring invocations.
        weights[panel_base + packet * ROWS + row] = decode_weights(code, 0u, dm * decode_scale_min(header, 2u * pair));
        weights[panel_base + (packet + 8u) * ROWS + row] = decode_weights(code, 4u, dm * decode_scale_min(header, 2u * pair + 1u));
    }
    let rounded_columns = (columns + 3u) & ~3u;
    for (var i = thread; i < rounded_columns * PANEL_PACKETS; i += THREADS) {
        let column = i / PANEL_PACKETS;
        let packet = i % PANEL_PACKETS;
        var x = vec4<f16>(0.0h);
        if (column < columns) {
            x = vec4<f16>(src1[(input_offsets[column] + k_base) / 4u + packet]);
        }
        activations[column * PANEL_PACKETS + packet] = x;
    }
}
fn accumulate_columns(weight: vec4<f16>, x0: vec4<f16>, x1: vec4<f16>, x2: vec4<f16>, x3: vec4<f16>,
                      prior: vec4<f16>) -> vec4<f16> {
    var sum = prior;
    sum += weight.x * vec4<f16>(x0.x, x1.x, x2.x, x3.x);
    sum += weight.y * vec4<f16>(x0.y, x1.y, x2.y, x3.y);
    sum += weight.z * vec4<f16>(x0.z, x1.z, x2.z, x3.z);
    sum += weight.w * vec4<f16>(x0.w, x1.w, x2.w, x3.w);
    return sum;
}

fn tiled_few_columns(thread: u32, row_base: u32, bank: u32, columns: u32) {
    let projection = thread / PROJECTION_THREADS;
    let row = thread % PROJECTION_THREADS;
    let panel_base = projection * PANEL_PACKETS * ROWS;
    var sum = vec4<f16>(0.0h);
    for (var k_base = 0u; k_base < params.k; k_base += PANEL) {
        stage_tiles(thread, row_base, bank, columns, k_base);
        workgroupBarrier();
        for (var packet = 0u; packet < PANEL_PACKETS; packet++) {
            let weight = weights[panel_base + packet * ROWS + row];
            let x0 = activations[packet];
            let x1 = activations[PANEL_PACKETS + packet];
            let x2 = activations[2u * PANEL_PACKETS + packet];
            let x3 = activations[3u * PANEL_PACKETS + packet];
            sum = accumulate_columns(weight, x0, x1, x2, x3, sum);
        }
        workgroupBarrier();
    }
    if (projection == 0u) {
        weights[row] = sum;
    }
    workgroupBarrier();
    if (projection == 1u) {
        for (var column = 0u; column < columns; column++) {
            let a = f32(weights[row][column]);
            let b = f32(sum[column]);
            dst[output_offsets[column] + row_base + row] = a / (1.0 + exp(-a)) * b;
        }
    }
}

fn tiled(thread: u32, row_base: u32, bank: u32, columns: u32) {
    let projection = thread / PROJECTION_THREADS;
    let local = thread % PROJECTION_THREADS;
    let local_row = local % 8u;
    let column_group = local / 8u;
    let first_column = 4u * column_group;
    let panel_base = projection * PANEL_PACKETS * ROWS;
    var sums: array<vec4<f16>, ROWS / 8u>;
    for (var k_base = 0u; k_base < params.k; k_base += PANEL) {
        stage_tiles(thread, row_base, bank, columns, k_base);
        workgroupBarrier();
        if (first_column < columns) {
            for (var packet = 0u; packet < PANEL_PACKETS; packet++) {
                let x0 = activations[first_column * PANEL_PACKETS + packet];
                let x1 = activations[(first_column + 1u) * PANEL_PACKETS + packet];
                let x2 = activations[(first_column + 2u) * PANEL_PACKETS + packet];
                let x3 = activations[(first_column + 3u) * PANEL_PACKETS + packet];
                for (var i = 0u; i < ROWS / 8u; i++) {
                    let weight = weights[panel_base + packet * ROWS + i * 8u + local_row];
                    sums[i] = accumulate_columns(weight, x0, x1, x2, x3, sums[i]);
                }
            }
        }
        workgroupBarrier();
    }
    // Reuse the dead weight staging area for the gate accumulators.
    let exchange_base = column_group * ROWS + local_row;
    if (projection == 0u && first_column < columns) {
        for (var i = 0u; i < ROWS / 8u; i++) {
            weights[exchange_base + i * 8u] = sums[i];
        }
    }
    workgroupBarrier();
    if (projection == 1u && first_column < columns) {
        for (var column = 0u; column < min(4u, columns - first_column); column++) {
            let base = output_offsets[first_column + column] + row_base + local_row;
            for (var i = 0u; i < ROWS / 8u; i++) {
                let a = f32(weights[exchange_base + i * 8u][column]);
                let b = f32(sums[i][column]);
                dst[base + i * 8u] = a / (1.0 + exp(-a)) * b;
            }
        }
    }
}


@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) thread: u32) {
    let row_groups = params.m / ROWS;
    let linear = group.y * groups.x + group.x;
    let tile = linear / row_groups;
    let row_base = (linear % row_groups) * ROWS;
    let live = tile < ids_tiles[0];
    if (thread == 0u) {
        column_count = select(0u, ids_tiles[3u + 3u * tile], live);
    }
    let columns = workgroupUniformLoad(&column_count);
    if (columns == 0u) {
        return;
    }
    let expert = ids_tiles[1u + 3u * tile];
    let first_slot = ids_tiles[2u + 3u * tile];
    if (thread < columns) {
        let slot = ids_slot_pos[first_slot + thread];
        input_offsets[thread] = params.offset_src1 + (slot / params.n_expert_used) * params.stride_12 +
            ((slot % params.n_expert_used) % params.b_ne1) * params.stride_11;
        output_offsets[thread] = params.offset_dst + slot * params.m;
    }
    workgroupBarrier();
    let offset = select(params.offset_src0, params.offset_up, thread >= PROJECTION_THREADS);
    let bank = offset + expert * params.stride_02;
    if (columns <= 4u) {
        tiled_few_columns(thread, row_base, bank, columns);
        return;
    }
    tiled(thread, row_base, bank, columns);
}
