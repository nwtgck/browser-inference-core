// Same tile index as the ranked-tile replay, with two statistics per group.
struct Params {
    mask_half_offset: u32,
    keys: u32,
    tokens: u32,
    tiles: u32,
    bitmap_offset: u32,
    list_offset: u32,
    list_stride: u32,
};
@group(0) @binding(0) var<storage, read_write> mask: array<u32>;
@group(0) @binding(1) var<storage, read_write> aux: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> bits: array<atomic<u32>, 4u * 608u * 2u>;
var<workgroup> unsupported: atomic<u32>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) tid: vec3<u32>) {
    let group = wg.x;
    for (var i = tid.x; i < 4u * params.tiles * 2u; i += 128u) {
        atomicStore(&bits[i], 0u);
    }
    if (tid.x == 0u) { atomicStore(&unsupported, 0u); }
    workgroupBarrier();
    for (var i = tid.x; i < 4u * params.keys; i += 128u) {
        let q = i / params.keys;
        let row = i % params.keys;
        let token = group * 4u + q;
        if (token >= params.tokens) { continue; }
        let half_idx = params.mask_half_offset + token * params.keys + row;
        let raw = (mask[half_idx >> 1u] >> (16u * (half_idx & 1u))) & 0xffffu;
        if (raw != 0u && raw != 0xfc00u) { atomicOr(&unsupported, 1u); }
        if (raw != 0xfc00u) {
            let tile = row / 54u;
            let local = row % 54u;
            let at = (q * params.tiles + tile) * 2u + local / 32u;
            atomicOr(&bits[at], 1u << (local % 32u));
        }
    }
    workgroupBarrier();
    for (var i = tid.x; i < 4u * params.tiles * 2u; i += 128u) {
        let q = i / (params.tiles * 2u);
        let token = group * 4u + q;
        if (token < params.tokens) {
            let at = params.bitmap_offset + token * params.tiles * 2u + i % (params.tiles * 2u);
            aux[at] = atomicLoad(&bits[i]);
        }
    }
    if (tid.x == 0u) {
        let out = params.list_offset + group * params.list_stride;
        var count = 0u;
        var live_rows = 0u;
        var visited_rows = 0u;
        for (var tile = 0u; tile < params.tiles; tile += 1u) {
            var low = 0u;
            var high = 0u;
            for (var q = 0u; q < 4u; q += 1u) {
                let at = (q * params.tiles + tile) * 2u;
                low |= atomicLoad(&bits[at]);
                high |= atomicLoad(&bits[at + 1u]);
            }
            if ((low | high) != 0u) {
                aux[out + 2u + count] = tile;
                count += 1u;
                live_rows += countOneBits(low) + countOneBits(high);
                visited_rows += min(54u, params.keys - 54u * tile);
            }
        }
        aux[out] = count;
        aux[out + 1u] = atomicLoad(&unsupported);
        aux[out + 2u + params.tiles] = live_rows;
        aux[out + 3u + params.tiles] = visited_rows;
    }
}
