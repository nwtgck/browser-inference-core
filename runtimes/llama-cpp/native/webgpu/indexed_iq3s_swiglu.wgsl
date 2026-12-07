enable subgroups;
enable f16;

fn get_byte(value: u32, index: u32) -> u32 {
    return (value >> (index * 8)) & 0xFF;
}

fn get_byte_i32(value: u32, index: u32) -> i32 {
    return bitcast<i32>(((value >> (index * 8)) & 0xFF) << 24) >> 24;
}

fn f16_from_u16(bits: u32) -> f16 {
    let packed = unpack2x16float(bits);
    return f16(packed[0]);
}

fn load_u16_at_src0(byte_offset: u32) -> u32 {
    let word = src0[byte_offset / 4u];
    let shift = (byte_offset & 0x2u) * 8u;
    return (word >> shift) & 0xFFFFu;
}

// Always reads the 4-byte-aligned word containing byte_offset.
// Caller extracts the 16-bit half it needs via & 0xFFFFu or >> 16u.
// this is used in k-quants for better performance
fn load_u32_at_src0_aligned(byte_offset: u32) -> u32 {
    return src0[(byte_offset & ~3u) / 4u];
}

fn load_u32_at_src0(byte_offset: u32) -> u32 {
    let word_idx = byte_offset / 4u;
    let shift = (byte_offset & 0x3u) * 8u;
    let lo = src0[word_idx];
    let hi = src0[word_idx + select(0u, 1u, shift != 0u)];
    return (lo >> shift) | (hi << ((32u - shift) & 31u));
}

fn load_f16_at_src0(byte_offset: u32) -> f16 {
    let packed = unpack2x16float(load_u16_at_src0(byte_offset));
    return f16(packed[0]);
}

fn load_f16_as_f32_at_src0(byte_offset: u32) -> f32 {
    let word = src0[byte_offset / 4u];
    let shift = (byte_offset & 0x2u) * 8u;
    let d_bits = (word >> shift) & 0xFFFFu;
    return unpack2x16float(d_bits)[0];
}

// bf16 helpers

const iq3s_grid = array<u32, 512>(
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101
);

fn byte_of(v: u32, b: u32) -> u32 {
    return (v >> (b * 8u)) & 0xFFu;
}

fn sbyte_of(v: u32, b: u32) -> i32 {
    let raw = i32((v >> (b * 8u)) & 0xFFu);
    return select(raw, raw - 256, raw >= 128);
}

fn inner_dot(src0_val: u32, src1_val: f32) -> f32 {
    return f32(src0_val) * f32(src1_val);
}

fn accumulate_vec_dot(thread_id: u32, row_base: u32, src0_batch_offset: u32, src1_idx_base: u32) -> array<array<f32, 4>, 1> {
    var acc: array<array<f32, 4>, 1>;

    let tid = thread_id % 16;
    let block_group = thread_id / 16;
    let num_block_groups: u32 = 32 / 16;

    let sub_blk = tid / 2u;
    let half    = tid % 2u;
    let slot0   = half * 2u;
    let y_offset = sub_blk * 32u + slot0 * 8u;

    let num_blocks = params.k / 256;

    for (var block = block_group; block < num_blocks; block += num_block_groups) {
        let x_base = src1_idx_base + block * 256 + y_offset;
        var x_block: array<array<f32, 16>, 1>;
        for (var col = 0u; col < 1;col += 1) {
            for (var i = 0u; i < 16u; i++) {
                x_block[col][i] = f32(src1[x_base + col * params.stride_11 + i]);
            }
        }
        for (var row = 0u; row < 2u; row++) {
            let output_row = row_base + row;
            if (output_row < params.m) {
                let block_byte_base = (src0_batch_offset + output_row * params.stride_01 + block) * 110;
                let d = f32(load_f16_at_src0(block_byte_base));
                let selected_qs = load_u32_at_src0(block_byte_base + 2u + sub_blk * 8u + half * 4u);
                let qh_byte_offset = block_byte_base + 66u + sub_blk;
                let qh_word = load_u32_at_src0_aligned(qh_byte_offset);
                let qh_byte = get_byte(qh_word, qh_byte_offset & 3u);
                let sign_pair = load_u16_at_src0(block_byte_base + 74u + sub_blk * 4u + half * 2u);
                let scale_byte_offset = block_byte_base + 106u + sub_blk / 2u;
                let sc_word = load_u32_at_src0_aligned(scale_byte_offset);
                let scales_byte = get_byte(sc_word, scale_byte_offset & 3u);
                let sub_scale = (scales_byte >> (4u * (sub_blk % 2u))) & 0xFu;
                let db = d * (1.0 + 2.0 * f32(sub_scale));

                for (var col = 0u;col < 1;col += 1) {
                    var row_sum = 0.0;
                    for (var ll = 0u; ll < 2u; ll++) {
                        let l = slot0 + ll;
                        let qs_word = selected_qs;
                        let byte_pos = (l % 2u) * 2u;
                        let qs0 = (qs_word >> (byte_pos * 8u)) & 0xFFu;
                        let qs1 = (qs_word >> ((byte_pos + 1u) * 8u)) & 0xFFu;
                        let grid_idx_1 = qs0 | (((qh_byte >> (2u * l)) & 1u) << 8u);
                        let grid_idx_2 = qs1 | (((qh_byte >> (2u * l + 1u)) & 1u) << 8u);
                        let sign_byte = get_byte(sign_pair, ll);
                        let grid1 = iq3s_grid[grid_idx_1];
                        let grid2 = iq3s_grid[grid_idx_2];
                        for (var j = 0u; j < 4u; j++) {
                            let b1 = f32((grid1 >> (j * 8u)) & 0xFFu);
                            let b2 = f32((grid2 >> (j * 8u)) & 0xFFu);
                            let s1 = select(1.0, -1.0, ((sign_byte >> j) & 1u) != 0u);
                            let s2 = select(1.0, -1.0, ((sign_byte >> (j + 4u)) & 1u) != 0u);
                            row_sum += db * b1 * s1 * x_block[col][ll * 8u + j];
                            row_sum += db * b2 * s2 * x_block[col][ll * 8u + j + 4u];
                        }
                    }
                    acc[col][row] += row_sum;
                }
            }
        }
        for (var row = 2u; row < 4; row++) {
            let output_row = row_base + row;
            if (output_row < params.m) {
                let block_byte_base = (src0_batch_offset + output_row * params.stride_01 + block) * 110;
                let d = f32(load_f16_at_src0(block_byte_base));
                let selected_qs = load_u32_at_src0(block_byte_base + 2u + sub_blk * 8u + half * 4u);
                let qh_byte_offset = block_byte_base + 66u + sub_blk;
                let qh_word = load_u32_at_src0_aligned(qh_byte_offset);
                let qh_byte = get_byte(qh_word, qh_byte_offset & 3u);
                let sign_pair = load_u16_at_src0(block_byte_base + 74u + sub_blk * 4u + half * 2u);
                let scale_byte_offset = block_byte_base + 106u + sub_blk / 2u;
                let sc_word = load_u32_at_src0_aligned(scale_byte_offset);
                let scales_byte = get_byte(sc_word, scale_byte_offset & 3u);
                let sub_scale = (scales_byte >> (4u * (sub_blk % 2u))) & 0xFu;
                let db = d * (1.0 + 2.0 * f32(sub_scale));

                for (var col = 0u;col < 1;col += 1) {
                    var row_sum = 0.0;
                    for (var ll = 0u; ll < 2u; ll++) {
                        let l = slot0 + ll;
                        let qs_word = selected_qs;
                        let byte_pos = (l % 2u) * 2u;
                        let qs0 = (qs_word >> (byte_pos * 8u)) & 0xFFu;
                        let qs1 = (qs_word >> ((byte_pos + 1u) * 8u)) & 0xFFu;
                        let grid_idx_1 = qs0 | (((qh_byte >> (2u * l)) & 1u) << 8u);
                        let grid_idx_2 = qs1 | (((qh_byte >> (2u * l + 1u)) & 1u) << 8u);
                        let sign_byte = get_byte(sign_pair, ll);
                        let grid1 = iq3s_grid[grid_idx_1];
                        let grid2 = iq3s_grid[grid_idx_2];
                        for (var j = 0u; j < 4u; j++) {
                            let b1 = f32((grid1 >> (j * 8u)) & 0xFFu);
                            let b2 = f32((grid2 >> (j * 8u)) & 0xFFu);
                            let s1 = select(1.0, -1.0, ((sign_byte >> j) & 1u) != 0u);
                            let s2 = select(1.0, -1.0, ((sign_byte >> (j + 4u)) & 1u) != 0u);
                            row_sum += db * b1 * s1 * x_block[col][ll * 8u + j];
                            row_sum += db * b2 * s2 * x_block[col][ll * 8u + j + 4u];
                        }
                    }
                    acc[col][row] += row_sum;
                }
            }
        }
    }

    return acc;
}

struct MulMatIdVecParams {
    offset_src0: u32,
    offset_src1: u32,
    offset_ids: u32,
    offset_dst: u32,

    k: u32,
    m: u32,
    n_expert: u32,
    n_expert_used: u32,
    b_ne1: u32,

    stride_01: u32,
    stride_11: u32,
    stride_02: u32,
    stride_12: u32,
    offset_src0_up: u32,
};

@group(0) @binding(0) var<storage, read_write> src0: array<u32>; // [cols, rows, n_expert]
@group(0) @binding(1) var<storage, read_write> src1: array<f32>; // [cols, b_ne1, n_tokens(1)]
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;        // [n_experd_used, n_tokens(1)]
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;   // [rows, n_expert_used, n_tokens(1)]

// "mul_mat_vec_acc.tmpl" requires params.k, params.m, params.stride_01
@group(0) @binding(5) var<uniform> params: MulMatIdVecParams;

@group(0) @binding(4) var<storage, read_write> up_weights: array<u32>;

fn load_u16_at_src0_up(byte_offset: u32) -> u32 {
    let word = up_weights[byte_offset / 4u];
    let shift = (byte_offset & 0x2u) * 8u;
    return (word >> shift) & 0xFFFFu;
}

fn load_u32_at_src0_up(byte_offset: u32) -> u32 {
    let word_idx = byte_offset / 4u;
    let shift = (byte_offset & 0x3u) * 8u;
    let lo = up_weights[word_idx];
    let hi = up_weights[word_idx + select(0u, 1u, shift != 0u)];
    return (lo >> shift) | (hi << ((32u - shift) & 31u));
}

fn load_u32_at_src0_aligned_up(byte_offset: u32) -> u32 {
    return up_weights[(byte_offset & ~3u) / 4u];
}

fn load_f16_at_src0_up(byte_offset: u32) -> f16 {
    let packed = unpack2x16float(load_u16_at_src0_up(byte_offset));
    return f16(packed[0]);
}

fn accumulate_vec_dot_up(thread_id: u32, row_base: u32, src0_batch_offset: u32, src1_idx_base: u32) -> array<array<f32, 4>, 1> {
    var acc: array<array<f32, 4>, 1>;

    let tid = thread_id % 16;
    let block_group = thread_id / 16;
    let num_block_groups: u32 = 32 / 16;

    let sub_blk = tid / 2u;
    let half    = tid % 2u;
    let slot0   = half * 2u;
    let y_offset = sub_blk * 32u + slot0 * 8u;

    let num_blocks = params.k / 256;

    for (var block = block_group; block < num_blocks; block += num_block_groups) {
        let x_base = src1_idx_base + block * 256 + y_offset;
        var x_block: array<array<f32, 16>, 1>;
        for (var col = 0u; col < 1;col += 1) {
            for (var i = 0u; i < 16u; i++) {
                x_block[col][i] = f32(src1[x_base + col * params.stride_11 + i]);
            }
        }
        for (var row = 0u; row < 2u; row++) {
            let output_row = row_base + row;
            if (output_row < params.m) {
                let block_byte_base = (src0_batch_offset + output_row * params.stride_01 + block) * 110;
                let d = f32(load_f16_at_src0_up(block_byte_base));
                let selected_qs = load_u32_at_src0_up(block_byte_base + 2u + sub_blk * 8u + half * 4u);
                let qh_byte_offset = block_byte_base + 66u + sub_blk;
                let qh_word = load_u32_at_src0_aligned_up(qh_byte_offset);
                let qh_byte = get_byte(qh_word, qh_byte_offset & 3u);
                let sign_pair = load_u16_at_src0_up(block_byte_base + 74u + sub_blk * 4u + half * 2u);
                let scale_byte_offset = block_byte_base + 106u + sub_blk / 2u;
                let sc_word = load_u32_at_src0_aligned_up(scale_byte_offset);
                let scales_byte = get_byte(sc_word, scale_byte_offset & 3u);
                let sub_scale = (scales_byte >> (4u * (sub_blk % 2u))) & 0xFu;
                let db = d * (1.0 + 2.0 * f32(sub_scale));

                for (var col = 0u;col < 1;col += 1) {
                    var row_sum = 0.0;
                    for (var ll = 0u; ll < 2u; ll++) {
                        let l = slot0 + ll;
                        let qs_word = selected_qs;
                        let byte_pos = (l % 2u) * 2u;
                        let qs0 = (qs_word >> (byte_pos * 8u)) & 0xFFu;
                        let qs1 = (qs_word >> ((byte_pos + 1u) * 8u)) & 0xFFu;
                        let grid_idx_1 = qs0 | (((qh_byte >> (2u * l)) & 1u) << 8u);
                        let grid_idx_2 = qs1 | (((qh_byte >> (2u * l + 1u)) & 1u) << 8u);
                        let sign_byte = get_byte(sign_pair, ll);
                        let grid1 = iq3s_grid[grid_idx_1];
                        let grid2 = iq3s_grid[grid_idx_2];
                        for (var j = 0u; j < 4u; j++) {
                            let b1 = f32((grid1 >> (j * 8u)) & 0xFFu);
                            let b2 = f32((grid2 >> (j * 8u)) & 0xFFu);
                            let s1 = select(1.0, -1.0, ((sign_byte >> j) & 1u) != 0u);
                            let s2 = select(1.0, -1.0, ((sign_byte >> (j + 4u)) & 1u) != 0u);
                            row_sum += db * b1 * s1 * x_block[col][ll * 8u + j];
                            row_sum += db * b2 * s2 * x_block[col][ll * 8u + j + 4u];
                        }
                    }
                    acc[col][row] += row_sum;
                }
            }
        }
        for (var row = 2u; row < 4; row++) {
            let output_row = row_base + row;
            if (output_row < params.m) {
                let block_byte_base = (src0_batch_offset + output_row * params.stride_01 + block) * 110;
                let d = f32(load_f16_at_src0_up(block_byte_base));
                let selected_qs = load_u32_at_src0_up(block_byte_base + 2u + sub_blk * 8u + half * 4u);
                let qh_byte_offset = block_byte_base + 66u + sub_blk;
                let qh_word = load_u32_at_src0_aligned_up(qh_byte_offset);
                let qh_byte = get_byte(qh_word, qh_byte_offset & 3u);
                let sign_pair = load_u16_at_src0_up(block_byte_base + 74u + sub_blk * 4u + half * 2u);
                let scale_byte_offset = block_byte_base + 106u + sub_blk / 2u;
                let sc_word = load_u32_at_src0_aligned_up(scale_byte_offset);
                let scales_byte = get_byte(sc_word, scale_byte_offset & 3u);
                let sub_scale = (scales_byte >> (4u * (sub_blk % 2u))) & 0xFu;
                let db = d * (1.0 + 2.0 * f32(sub_scale));

                for (var col = 0u;col < 1;col += 1) {
                    var row_sum = 0.0;
                    for (var ll = 0u; ll < 2u; ll++) {
                        let l = slot0 + ll;
                        let qs_word = selected_qs;
                        let byte_pos = (l % 2u) * 2u;
                        let qs0 = (qs_word >> (byte_pos * 8u)) & 0xFFu;
                        let qs1 = (qs_word >> ((byte_pos + 1u) * 8u)) & 0xFFu;
                        let grid_idx_1 = qs0 | (((qh_byte >> (2u * l)) & 1u) << 8u);
                        let grid_idx_2 = qs1 | (((qh_byte >> (2u * l + 1u)) & 1u) << 8u);
                        let sign_byte = get_byte(sign_pair, ll);
                        let grid1 = iq3s_grid[grid_idx_1];
                        let grid2 = iq3s_grid[grid_idx_2];
                        for (var j = 0u; j < 4u; j++) {
                            let b1 = f32((grid1 >> (j * 8u)) & 0xFFu);
                            let b2 = f32((grid2 >> (j * 8u)) & 0xFFu);
                            let s1 = select(1.0, -1.0, ((sign_byte >> j) & 1u) != 0u);
                            let s2 = select(1.0, -1.0, ((sign_byte >> (j + 4u)) & 1u) != 0u);
                            row_sum += db * b1 * s1 * x_block[col][ll * 8u + j];
                            row_sum += db * b2 * s2 * x_block[col][ll * 8u + j + 4u];
                        }
                    }
                    acc[col][row] += row_sum;
                }
            }
        }
    }

    return acc;
}

fn op(a: f32, b: f32) -> f32 {
    return a / (1.0 + exp(-a)) * b;
}

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>
  , @builtin(subgroup_id) subgroup_id: u32,
    @builtin(subgroup_invocation_id) subgroup_invocation_id: u32,
    @builtin(num_subgroups) num_subgroups: u32,
    @builtin(subgroup_size) subgroup_size: u32
) {

    let thread_id = local_id.x;

    let rows_per_wg: u32 = (128 / 32) * 4;
    let output_groups: u32 = (params.m + rows_per_wg - 1u) / rows_per_wg;
    let wg_linear = wg_id.y * num_wg.x + wg_id.x;

    let slot = wg_linear / output_groups;
    if (slot >= params.n_expert_used) {
        return;
    }
    let id_offset = slot;
    let activation_offset = (slot % params.b_ne1) * params.stride_11;

    let own_expert = ids[params.offset_ids + id_offset];
    let row_base   = (wg_linear % output_groups) * rows_per_wg + subgroup_id * 4;

    // Match the canonical indexed matvec: -1 owns no expert, but every
    // invocation must still reach the subgroup collectives below.
    let skipped = i32(own_expert) == -1;
    let expert_blocks = select(own_expert, 0u, skipped) * params.stride_02;
    let src0_batch_offset = params.offset_src0 + expert_blocks;
    let src0_up_batch_offset = params.offset_src0_up + expert_blocks;
    let src1_idx_base     = params.offset_src1 + activation_offset;
    let dst_idx_base      = params.offset_dst + slot * params.m + row_base;

    let expected_subgroups: u32 = 128 / 32;
    let owns_rows = subgroup_id < expected_subgroups;
    var acc: array<array<f32, 4>, 1>;
    if (num_subgroups == expected_subgroups) {
        // All workgroup invocations fit exactly in full subgroups. Preserve
        // the original accumulator call and floating-point operation order.
        if (!skipped) {
            acc = accumulate_vec_dot(subgroup_invocation_id, row_base, src0_batch_offset, src1_idx_base);
        }
    } else {
        // subgroup_size is a maximum: legal partial subgroups may have fewer
        // active invocations. Compute-stage lane IDs are dense from zero.
        let active_count = subgroupAdd(1u);
        if (owns_rows && !skipped) {
            for (var virtual_tid = subgroup_invocation_id; virtual_tid < 32; virtual_tid += active_count) {
                let partial = accumulate_vec_dot(virtual_tid, row_base, src0_batch_offset, src1_idx_base);
                for (var col = 0u; col < 1; col++) {
                    for (var row = 0u; row < 4; row++) {
                        acc[col][row] += partial[col][row];
                    }
                }
            }
        }
    }
    var up_acc: array<array<f32, 4>, 1>;
    if (num_subgroups == expected_subgroups) {
        // All workgroup invocations fit exactly in full subgroups. Preserve
        // the original accumulator call and floating-point operation order.
        if (!skipped) {
            up_acc = accumulate_vec_dot_up(subgroup_invocation_id, row_base, src0_up_batch_offset, src1_idx_base);
        }
    } else {
        // subgroup_size is a maximum: legal partial subgroups may have fewer
        // active invocations. Compute-stage lane IDs are dense from zero.
        let active_count = subgroupAdd(1u);
        if (owns_rows && !skipped) {
            for (var virtual_tid = subgroup_invocation_id; virtual_tid < 32; virtual_tid += active_count) {
                let partial = accumulate_vec_dot_up(virtual_tid, row_base, src0_up_batch_offset, src1_idx_base);
                for (var col = 0u; col < 1; col++) {
                    for (var row = 0u; row < 4; row++) {
                        up_acc[col][row] += partial[col][row];
                    }
                }
            }
        }
    }
    // Extra partial subgroups still reach every collective in uniform flow;
    // only the expected subgroups access source rows or write output rows.

    for (var row = 0u; row < 4; row++) {
        let total = subgroupAdd(acc[0][row]);
        let up_total = subgroupAdd(up_acc[0][row]);
        if (owns_rows && subgroup_invocation_id == 0u && row_base + row < params.m) {
            dst[dst_idx_base + row] = op(total, up_total);
        }
    }
}
