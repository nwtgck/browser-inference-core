struct Params {
    list_offset: u32,
    list_stride: u32,
    tiles: u32,
    query_groups: u32,
    attention_groups: u32,
#ifdef BICORE_QSA_PREFILL_PAIRED_SELECT
    relaxed_tile_limit: u32,
#endif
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
#ifdef BICORE_QSA_PREFILL_PAIRED_SELECT
struct FallbackDispatch {
    x: atomic<u32>,
    y: u32,
    z: u32,
};
@group(0) @binding(2) var<storage, read_write> fallback_dispatch: FallbackDispatch;
@group(0) @binding(3) var<uniform> params: Params;
#else
@group(0) @binding(2) var<uniform> params: Params;
#endif

@compute @workgroup_size(1)
fn main() {
#ifdef BICORE_QSA_PREFILL_PAIRED_SELECT
    atomicStore(&fallback_dispatch.x, 0u);
    fallback_dispatch.y = 1u;
    fallback_dispatch.z = 1u;
#endif
    var unsupported = 0u;
    var live_rows = 0u;
    var visited_rows = 0u;
#ifdef BICORE_QSA_PREFILL_PAIRED_SELECT
    var allow_relaxed = params.relaxed_tile_limit != 0u;
#endif
    for (var group = 0u; group < params.query_groups; group += 1u) {
        let at = params.list_offset + group * params.list_stride;
#ifdef BICORE_QSA_PREFILL_PAIRED_SELECT
        allow_relaxed = allow_relaxed && aux[at] <= params.relaxed_tile_limit;
#endif
        unsupported |= aux[at + 1u];
        live_rows += aux[at + 2u + params.tiles];
        visited_rows += aux[at + 3u + params.tiles];
    }

    // Experimental threshold for the measured key/tile distribution. It is
    // independent of the number of rows in completely hidden tiles.
    var density_ok = live_rows * 4u <= visited_rows * 3u;
#ifdef BICORE_QSA_PREFILL_PAIRED_SELECT
    density_ok = density_ok || (allow_relaxed && live_rows * 10u <= visited_rows * 9u);
#endif
    let sparse = unsupported == 0u && visited_rows > 0u && density_ok;
    indirect[0] = Dispatch(select(params.attention_groups, 0u, sparse), 1u, 1u);
    indirect[1] = Dispatch(select(0u, params.tiles, sparse), 1u, 1u);
#ifdef BICORE_QSA_PREFILL_PAIRED_SELECT
    let sparse_groups = params.attention_groups / 2u;
#else
    let sparse_groups = params.attention_groups;
#endif
    indirect[2] = Dispatch(select(0u, sparse_groups, sparse), 1u, 1u);
}
