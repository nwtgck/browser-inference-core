
override ple_rows_per_shard: u32 = 1u;

fn find_ple_location(row: u32) -> PleLocation {
    if (row >= params.history.w) {
        return PleLocation(missing, 0u);
    }
    let shard = row / ple_rows_per_shard;
    let local_row = row % ple_rows_per_shard;
    let row_words = ple_payload_words();
    if (local_row >= ple_shard_extent(shard) / row_words) {
        return PleLocation(missing, 0u);
    }
    return PleLocation(shard, local_row * row_words);
}
