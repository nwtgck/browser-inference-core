struct Params {
    list_offset: u32,
    list_stride: u32,
    tiles: u32,
    query_groups: u32,
    attention_groups: u32,
};
// Indirect dispatch arguments have a 12 B stride. A vec3 array would
// give each entry a 16 B stride.
struct Dispatch {
    x: u32,
    y: u32,
    z: u32,
};
@group(0) @binding(0) var<storage, read_write> aux: array<u32>;
@group(0) @binding(1) var<storage, read_write> indirect: array<Dispatch>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(1)
fn main() {
    var unsupported = 0u;
    var live_rows = 0u;
    var visited_rows = 0u;
    for (var group = 0u; group < params.query_groups; group += 1u) {
        let at = params.list_offset + group * params.list_stride;
        unsupported |= aux[at + 1u];
        live_rows += aux[at + 2u + params.tiles];
        visited_rows += aux[at + 3u + params.tiles];
    }

    // Experimental threshold for the measured key/tile distribution. It is
    // independent of the number of rows in completely hidden tiles.
    let sparse = unsupported == 0u && visited_rows > 0u && live_rows * 4u <= visited_rows * 3u;
    indirect[0] = Dispatch(select(params.attention_groups, 0u, sparse), 1u, 1u);
    indirect[1] = Dispatch(select(0u, params.tiles, sparse), 1u, 1u);
    indirect[2] = Dispatch(select(0u, params.attention_groups, sparse), 1u, 1u);
}
