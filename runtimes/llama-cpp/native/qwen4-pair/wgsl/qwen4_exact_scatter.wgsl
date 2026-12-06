
struct Params {
    stamp: u32, expected: u32, embd_count: u32, ple_count: u32,
    src_embd: u32, src_ple: u32, dst_embd: u32, dst_ple: u32,
    verify_backup: u32, pad1: u32, pad2: u32, pad3: u32,
}
@group(0) @binding(0) var<storage, read> selector: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> dest: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read_write> receipt: array<u32>;
@group(0) @binding(5) var<storage, read> progress: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let backed_up = params.verify_backup == 0u || progress[0] == selector[1];
    let valid = backed_up && selector[0] == params.expected && selector[1] == params.stamp;
    let column = gid.x;
    if (column == 0u) {
        receipt[0] = selector[0];
        receipt[1] = selector[1];
        receipt[2] = u32(valid);
        receipt[3] = u32(valid);
    }
    if (!valid) { return; }
    if (column < params.embd_count) {
        dest[params.dst_embd + column] = source[params.src_embd + column];
    }
    if (column < params.ple_count) {
        dest[params.dst_ple + column] = source[params.src_ple + column];
    }
}
