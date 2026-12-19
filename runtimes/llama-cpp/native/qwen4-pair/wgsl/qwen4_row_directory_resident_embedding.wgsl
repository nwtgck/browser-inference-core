
override embedding_format: u32 = 0u; // 1 = Q4_K, 2 = Q8_0, 3 = BF16
override embedding_base_words: u32 = 0u;
override resident_ple_rows: u32 = 0u;
override resident_generation: u32 = 1u;
var<workgroup> invalid_embedding_scale: array<u32, 64>;

fn embedding_row_words() -> u32 {
    if (embedding_format == 3u) {
        return embedding_words / 2u;
    }
    return select(36u * (embedding_words / 256u), 17u * (embedding_words / 64u), embedding_format == 2u);
}

fn valid_inputs() -> bool {
    let alignment = select(select(256u, 64u, embedding_format == 2u), 2u, embedding_format == 3u);
    let extent = embedding_extent();
    let words = embedding_row_words();
    return (embedding_format >= 1u && embedding_format <= 3u) &&
        embedding_words % alignment == 0u && words != 0u &&
        params.history.w == resident_ple_rows && params.selector.z == resident_generation &&
        params.selector.w == resident_generation && embedding_base_words <= extent &&
        params.selector.y <= (extent - embedding_base_words) / words;
}

fn find_embedding_location(token: u32) -> PleLocation {
    if (token >= params.selector.y || !valid_inputs()) {
        return PleLocation(missing, 0u);
    }
    // Only the packed tensor uses this location; its reads use the fixed last shard.
    return PleLocation(0u, embedding_base_words + token * embedding_row_words());
}

fn embedding_byte(location: PleLocation, offset: u32) -> u32 {
    return (embedding_word(location.base + offset / 4u) >> (8u * (offset % 4u))) & 255u;
}

fn embedding_half(location: PleLocation, offset: u32) -> u32 {
    return embedding_byte(location, offset) | (embedding_byte(location, offset + 1u) << 8u);
}

fn embedding_half_finite(location: PleLocation, offset: u32) -> bool {
    return (embedding_byte(location, offset + 1u) & 124u) != 124u;
}

fn check_embedding_scales(lane: u32) {
    // BF16 has no scales, and conversion uses its exact bits.
    if (embedding_format == 3u) {
        return;
    }
    let location = find_embedding_location(selector.token);
    var valid = location.shard != missing;
    let block_width = select(256u, 32u, embedding_format == 2u);
    let block_bytes = select(144u, 34u, embedding_format == 2u);
    for (var block = lane; valid && block < embedding_words / block_width; block += width) {
        let start = block * block_bytes;
        valid = embedding_half_finite(location, start) &&
            (embedding_format == 2u || embedding_half_finite(location, start + 2u));
    }
    invalid_embedding_scale[lane] = u32(!valid);
}

fn embedding_scales_valid() -> bool {
    if (embedding_format == 3u) {
        return true;
    }
    var invalid = 0u;
    for (var lane = 0u; lane < width; lane++) {
        invalid |= invalid_embedding_scale[lane];
    }
    return invalid == 0u;
}

fn embedding_bits(location: PleLocation, column: u32) -> u32 {
    if (embedding_format == 3u) {
        let packed = embedding_word(location.base + column / 2u);
        return (packed >> (16u * (column % 2u))) << 16u;
    }
    if (embedding_format == 2u) {
        let block = (column / 32u) * 34u;
        let q = embedding_byte(location, block + 2u + column % 32u);
        return scaled_integer_f32_bits(embedding_half(location, block), i32(q) - select(0, 256, q >= 128u));
    }
    let block = (column / 256u) * 144u;
    let coordinate = column % 256u;
    let group = coordinate / 32u;
    var scale = 0u;
    var minimum = 0u;
    if (group < 4u) {
        scale = embedding_byte(location, block + 4u + group) & 63u;
        minimum = embedding_byte(location, block + 8u + group) & 63u;
    } else {
        let packed = embedding_byte(location, block + 8u + group);
        scale = (packed & 15u) | ((embedding_byte(location, block + group) >> 6u) << 4u);
        minimum = (packed >> 4u) | ((embedding_byte(location, block + 4u + group) >> 6u) << 4u);
    }
    let byte = embedding_byte(location, block + 16u + (group / 2u) * 32u + coordinate % 32u);
    let q = (byte >> ((group % 2u) * 4u)) & 15u;
    // The two products are representable exactly. Match the CPU's final F32 subtraction.
    let product = bitcast<f32>(scaled_integer_f32_bits(embedding_half(location, block), i32(scale * q)));
    let correction = bitcast<f32>(scaled_integer_f32_bits(embedding_half(location, block + 2u), i32(minimum)));
    return bitcast<u32>(product - correction);
}
