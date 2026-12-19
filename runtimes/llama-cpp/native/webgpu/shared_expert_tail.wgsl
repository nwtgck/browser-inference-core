struct Params {
    gate_offset: u32,
    shared_offset: u32,
    routed_offset: u32,
    output_offset: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
var<workgroup> products: array<f32, WG_SIZE>;

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let base = group.x * WG_SIZE;
    let probability = 1.0 / (1.0 + exp(-arena[params.gate_offset]));
    products[lane] = arena[params.shared_offset + base + lane] * probability;
    workgroupBarrier();
    // Preserve the separate F32 rounding of the original multiply.
    let reader = (lane + 1u) % WG_SIZE;
    let row = base + reader;
    arena[params.output_offset + row] = arena[params.routed_offset + row] + products[reader];
}
