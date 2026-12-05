struct Params {
    gate_offset: u32,
    shared_offset: u32,
    routed_offset: u32,
    residual_offset: u32,
    injection_offset: u32,
    gamma_offset: u32,
    raw_offset: u32,
    normalized_offset: u32,
    epsilon: f32,
    scatter_scale: f32,
    scatter_bias: f32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

const width = 2048u;
const lanes = 1024u;
const elements_per_lane = width / lanes;
var<workgroup> scatter: vec4<f32>;
var<workgroup> expert_probability: f32;
var<workgroup> sums: array<vec4<f32>, lanes>;

fn load_streams(base: u32, column: u32) -> vec4<f32> {
    return vec4<f32>(
        arena[base + column], arena[base + width + column],
        arena[base + 2u * width + column], arena[base + 3u * width + column]);
}

fn load_gamma(column: u32) -> vec4<f32> {
    let base = params.gamma_offset + column;
    return vec4<f32>(gamma[base], gamma[base + width], gamma[base + 2u * width], gamma[base + 3u * width]);
}

fn store_streams(base: u32, column: u32, value: vec4<f32>) {
    arena[base + column] = value.x;
    arena[base + width + column] = value.y;
    arena[base + 2u * width + column] = value.z;
    arena[base + 3u * width + column] = value.w;
}

@compute @workgroup_size(lanes)
fn main(@builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        let base = params.injection_offset;
        let logits = vec4<f32>(arena[base], arena[base + 1u], arena[base + 2u], arena[base + 3u]);
        let probability = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-logits));
        scatter = probability * params.scatter_scale + vec4<f32>(params.scatter_bias);
        expert_probability = 1.0 / (1.0 + exp(-arena[params.gate_offset]));
    }
    storageBarrier();
    workgroupBarrier();
    let scatter_weights = scatter;
    let shared_base = params.shared_offset + lane;
    let routed_base = params.routed_offset + lane;
    let partner = (lane + 1u) % lanes;
    let products = vec2<f32>(arena[shared_base], arena[shared_base + lanes]) * expert_probability;
    let routed = vec2<f32>(arena[routed_base], arena[routed_base + lanes]);
    sums[partner] = vec4<f32>(products, routed);
    workgroupBarrier();
    let terms = sums[lane];
    let mixed = terms.zw + terms.xy;
    // Both former storage results pass between lanes in F32. Use the existing
    // RMS scratch after everyone has read the previous phase.
    workgroupBarrier();
    sums[partner] = vec4<f32>(mixed, vec2<f32>(0.0));
    workgroupBarrier();
    // This rotates the column ownership by two. Write RMS partials back to
    // the original lane positions so the original reduction tree is retained.
    let current = sums[lane].xy;
    let column_lane = (lane + lanes - 2u) % lanes;
    workgroupBarrier();
    storageBarrier();

    var values: array<vec4<f32>, elements_per_lane>;
    var sum = vec4<f32>(0.0);
    for (var element = 0u; element < elements_per_lane; element += 1u) {
        let column = column_lane + element * lanes;
        let product = current[element] * scatter_weights;
        let value = load_streams(params.residual_offset, column) + product;
        store_streams(params.raw_offset, column, value);
        values[element] = value;
        sum += value * value;
    }
    sums[column_lane] = sum;
    workgroupBarrier();

    var stride = lanes / 2u;
    while (stride > 0u) {
        if (lane < stride) { sums[lane] += sums[lane + stride]; }
        stride /= 2u;
        workgroupBarrier();
    }
    let rms_scale = vec4<f32>(1.0) / sqrt(sums[0] / f32(width) + vec4<f32>(params.epsilon));
    storageBarrier();
    for (var element = 0u; element < elements_per_lane; element += 1u) {
        let column = column_lane + element * lanes;
        store_streams(params.normalized_offset, column, rms_scale * values[element] * load_gamma(column));
    }
}
