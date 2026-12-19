// Fresh proof of the exact F16 backing used immediately by the next dispatch.
struct Params {
    k_half_offset: u32,
    v_half_offset: u32,
    keys: u32,
    stride_k1: u32,
    stride_k2: u32,
    stride_v1: u32,
    stride_v2: u32,
    finite_offset: u32,
};
@group(0) @binding(0) var<storage, read_write> K: array<u32>;
@group(0) @binding(1) var<storage, read_write> V: array<u32>;
@group(0) @binding(2) var<storage, read_write> aux: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> risk: atomic<u32>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) tid: vec3<u32>) {
    if (tid.x == 0u) { atomicStore(&risk, 0u); }
    workgroupBarrier();
    let first = wg.x * 54u;
    let rows = min(54u, params.keys - first);
    var flags = 0u;
    for (var i = tid.x; i < rows * 128u * 4u; i += 128u) {
        let bank = i / (rows * 128u);
        let row = (i / 128u) % rows;
        let col = (i % 128u) * 2u;
        let head = bank & 1u;
        var raw = 0u;
        if (bank < 2u) {
            raw = K[(params.k_half_offset + (first + row) * params.stride_k1 + head * params.stride_k2 + col) >> 1u];
        } else {
            raw = V[(params.v_half_offset + (first + row) * params.stride_v1 + head * params.stride_v2 + col) >> 1u];
        }
        // Each half exponent is all ones exactly for Inf/NaN. No FP conversion.
        let exponent = raw & 0x7c007c00u;
        let nonfinite = ((exponent + 0x04000400u) & 0x80008000u) != 0u;
        if (nonfinite) { flags |= 1u << bank; }
    }
    if (flags != 0u) { atomicOr(&risk, flags); }
    workgroupBarrier();
    if (tid.x == 0u) { aux[params.finite_offset + wg.x] = atomicLoad(&risk); }
}
