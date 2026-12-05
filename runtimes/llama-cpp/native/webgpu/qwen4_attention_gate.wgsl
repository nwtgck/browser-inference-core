struct Params {
    gate_offset: u32,
    attention_offset: u32,
    output_offset: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
var<workgroup> probabilities: array<f32, WG_SIZE>;

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let base = group.x * WG_SIZE;
    let index = base + lane;
    let interleaved = index + (index / HEAD_WIDTH) * HEAD_WIDTH;
    probabilities[lane] = 1.0 / (1.0 + exp(-arena[params.gate_offset + interleaved]));
    workgroupBarrier();
    // Read through another lane to retain the original F32 sigmoid rounding.
    let reader = (lane + 1u) % WG_SIZE;
    let row = base + reader;
    arena[params.output_offset + row] = arena[params.attention_offset + row] * probabilities[reader];
}
