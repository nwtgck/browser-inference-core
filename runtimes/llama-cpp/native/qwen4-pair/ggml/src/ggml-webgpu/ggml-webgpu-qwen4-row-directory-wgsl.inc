static constexpr const char * qwen4_row_directory_common_shader = R"WGSL(
// Single-stream Qwen4 T1 input admission with F32 graph destinations.
struct Selector {
    token: u32,
    stamp: u32,
}

struct Receipt {
    token: u32,
    stamp: u32,
    found: u32,
    ready: u32,
}

struct Params {
    // Exact selector's unshifted 14-bit tag, vocabulary, and requested generations.
    selector: vec4<u32>,
    // Immediate predecessor, older predecessor, EOS and full PLE tensor row count.
    history: vec4<u32>,
    // Embedding and PLE destination word offsets, and whether backup is mandatory.
    destination: vec4<u32>,
    multiplier01: vec4<u32>,
    multiplier2: vec4<u32>,
    offsets: array<vec4<u32>, 4>,
    moduli: array<vec4<u32>, 4>,
}

struct PleLocation {
    shard: u32,
    base: u32,
}

struct U64 {
    lo: u32,
    hi: u32,
}

const missing = 0xffffffffu;
override heads: u32 = 16u;
override heads_per_ngram: u32 = 8u;
const ways = 4u;
override embedding_words: u32 = 2048u;
override ple_words: u32 = 128u;
override ple_q5_0: u32 = 0u;
override ple_q8_0: u32 = 0u;
override ple_iq4_nl: u32 = 0u;
const token_mask = 0x3ffffu;
const width = 64u;
const q5_block_bytes = 22u;
const q8_block_bytes = 34u;
const iq4_nl_block_bytes = 18u;
// The kvalues_iq4nl table in ggml-common.h.
const iq4_nl_values = array<i32, 16>(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

@group(0) @binding(0) var<storage, read> selector: Selector;
@group(0) @binding(3) var<storage, read_write> destination: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage, read_write> receipt: Receipt;
@group(0) @binding(6) var<storage, read> progress: array<u32>;
var<workgroup> locations: array<PleLocation, 17>;
var<workgroup> ready: u32;

fn packed_block_bytes() -> u32 {
    if (ple_iq4_nl != 0u) {
        return iq4_nl_block_bytes;
    }
    return select(q5_block_bytes, q8_block_bytes, ple_q8_0 != 0u);
}

fn packed_ple() -> bool {
    return ple_q5_0 != 0u || ple_q8_0 != 0u || ple_iq4_nl != 0u;
}

fn ple_payload_words() -> u32 {
    return select(ple_words, (ple_words / 32u) * packed_block_bytes() / 4u, packed_ple());
}

fn packed_byte(location: PleLocation, offset: u32) -> u32 {
    return (ple_word(location, offset / 4u) >> (8u * (offset % 4u))) & 255u;
}

fn packed_row_is_finite(location: PleLocation) -> bool {
    let block_bytes = packed_block_bytes();
    for (var block = 0u; block < 4u; block++) {
        let exponent = packed_byte(location, block * block_bytes + 1u) & 0x7cu;
        if (exponent == 0x7cu) {
            return false;
        }
    }
    return true;
}

// Finite fp16 scales times any signed integer in these formats are exactly representable
// as F32. Construct the bits to preserve subnormal scales and signed zero.
fn scaled_integer_f32_bits(scale: u32, quant: i32) -> u32 {
    let sign = ((scale & 0x8000u) << 16u) ^ select(0u, 0x80000000u, quant < 0);
    let exponent = (scale >> 10u) & 31u;
    let mantissa = (scale & 1023u) | select(0u, 1024u, exponent != 0u);
    let product = mantissa * u32(abs(quant));
    if (product == 0u) {
        return sign;
    }
    let leading = 31u - countLeadingZeros(product);
    let result_exponent = max(1u, exponent) + 102u + leading;
    let fraction = (product << (23u - leading)) & 0x7fffffu;
    return sign | (result_exponent << 23u) | fraction;
}

fn packed_f32_bits(location: PleLocation, column: u32) -> u32 {
    let base = (column / 32u) * packed_block_bytes();
    let index = column % 32u;
    let scale = packed_byte(location, base) | (packed_byte(location, base + 1u) << 8u);
    if (ple_q8_0 != 0u) {
        let value = packed_byte(location, base + 2u + index);
        return scaled_integer_f32_bits(scale, i32(value) - select(0, 256, value >= 128u));
    }
    if (ple_iq4_nl != 0u) {
        let value = packed_byte(location, base + 2u + index % 16u);
        let nibble = (value >> select(0u, 4u, index >= 16u)) & 15u;
        return scaled_integer_f32_bits(scale, iq4_nl_values[nibble]);
    }
    let low_byte = packed_byte(location, base + 6u + index % 16u);
    let low = (low_byte >> select(0u, 4u, index >= 16u)) & 15u;
    let high_byte = packed_byte(location, base + 2u + index / 8u);
    let high = (high_byte >> (index % 8u)) & 1u;
    return scaled_integer_f32_bits(scale, i32(low | (high << 4u)) - 16);
}

fn mul_words(value: u32, multiplier: U64) -> U64 {
    let mask = 65535u;
    let t0 = value & mask;
    let t1 = value >> 16u;
    let m0 = multiplier.lo & mask;
    let m1 = multiplier.lo >> 16u;
    let a = t0 * m0;
    let b = t0 * m1;
    let c = t1 * m0;
    let carry = (a >> 16u) + (b & mask) + (c & mask);
    return U64((a & mask) | (carry << 16u),
        t1 * m1 + (b >> 16u) + (c >> 16u) + (carry >> 16u) + value * multiplier.hi);
}

fn xor_words(left: U64, right: U64) -> U64 {
    return U64(left.lo ^ right.lo, left.hi ^ right.hi);
}

fn mod_word(word: u32, remainder: u32, modulus: u32) -> u32 {
    var rem = remainder;
    rem = ((rem << 8u) | (word >> 24u)) % modulus;
    rem = ((rem << 8u) | ((word >> 16u) & 255u)) % modulus;
    rem = ((rem << 8u) | ((word >> 8u) & 255u)) % modulus;
    return ((rem << 8u) | (word & 255u)) % modulus;
}

fn ple_row(current: u32, head: u32) -> u32 {
    let eos = params.history.z;
    let cut_previous = bitcast<i32>(params.history.x) < 0 || params.history.x == eos;
    let cut_older = cut_previous || bitcast<i32>(params.history.y) < 0 || params.history.y == eos;
    let previous = select(params.history.x, eos, cut_previous);
    let older = select(params.history.y, eos, cut_older);
    var mixed = mul_words(current, U64(params.multiplier01.x, params.multiplier01.y));
    mixed = xor_words(mixed, mul_words(previous, U64(params.multiplier01.z, params.multiplier01.w)));
    if (head >= heads_per_ngram) {
        mixed = xor_words(mixed, mul_words(older, U64(params.multiplier2.x, params.multiplier2.y)));
    }
    let offset = params.offsets[head / 4u][head % 4u];
    let modulus = params.moduli[head / 4u][head % 4u];
    if (modulus == 0u || modulus > 0x1000000u || offset >= params.history.w ||
        modulus > params.history.w - offset) {
        return missing;
    }
    return mod_word(mixed.lo, mod_word(mixed.hi, 0u, modulus), modulus) + offset;
}

fn fits_range(offset: u32, count: u32, extent: u32) -> bool {
    return offset <= extent && count <= extent - offset;
}

fn history_token_valid(token: u32) -> bool {
    return bitcast<i32>(token) < 0 || token < params.selector.y;
}

fn admitted() -> bool {
    let token = selector.token;
    let stamp = selector.stamp;
    if (token >= params.selector.y || token != (stamp & token_mask) || params.selector.x == 0u ||
        (stamp >> 18u) != params.selector.x ||
        (params.destination.z != 0u && progress[0] != stamp) ||
        params.selector.z == 0u || params.selector.w == 0u ||
        params.history.z >= params.selector.y ||
        !history_token_valid(params.history.x) || !history_token_valid(params.history.y)) {
        return false;
    }
    let output = arrayLength(&destination);
    let emb_dst = params.destination.x;
    let ple_dst = params.destination.y;
    let ple_count = heads * ple_words;
    if (!valid_inputs() || !fits_range(emb_dst, embedding_words, output) || !fits_range(ple_dst, ple_count, output)) {
        return false;
    }
    return emb_dst + embedding_words <= ple_dst || ple_dst + ple_count <= emb_dst;
}

@compute @workgroup_size(width)
fn main(@builtin(local_invocation_index) lane: u32) {
    if (lane <= heads) {
        var location = PleLocation(missing, 0u);
        if (admitted()) {
            if (lane == heads) {
                location = find_embedding_location(selector.token);
            } else {
                location = find_ple_location(ple_row(selector.token, lane));
                if (packed_ple() && location.shard != missing &&
                    !packed_row_is_finite(location)) {
                    location.shard = missing;
                }
            }
        }
        locations[lane] = location;
    }
    check_embedding_scales(lane);
    workgroupBarrier();
    if (lane == 0u) {
        var hit = embedding_scales_valid();
        for (var i = 0u; i <= heads; i++) {
            hit = hit && locations[i].shard != missing;
        }
        ready = u32(hit);
        receipt = Receipt(selector.token, selector.stamp, ready, ready);
    }
    workgroupBarrier();
    if (ready == 0u) {
        return;
    }

    let embedding = locations[heads];
    for (var column = lane; column < embedding_words; column += width) {
        destination[params.destination.x + column] = embedding_bits(embedding, column);
    }
    for (var column = lane; column < heads * ple_words; column += width) {
        let head = column / ple_words;
        let within_row = column % ple_words;
        let location = locations[head];
        if (packed_ple()) {
            destination[params.destination.y + column] = packed_f32_bits(location, within_row);
        } else {
            destination[params.destination.y + column] = ple_word(location, within_row);
        }
    }
}
)WGSL";

static constexpr const char * qwen4_row_directory_cached_embedding = R"WGSL(
struct Key {
    row: u32,
    model_generation: u32,
    cache_generation: u32,
}

struct Directory {
    model_generation: u32,
    cache_generation: u32,
    embeddings: u32,
    ple_rows: u32,
    entries: array<Key>,
}

@group(0) @binding(1) var<storage, read> directory: Directory;
@group(0) @binding(2) var<storage, read> source: array<u32>;

fn lookup(key: u32, start: u32, capacity: u32) -> u32 {
    if (key == missing) {
        return missing;
    }
    var hash = (key ^ (key >> 16u)) * 0x7feb352du;
    hash = (hash ^ (hash >> 15u)) * 0x846ca68bu;
    hash ^= hash >> 16u;
    let begin = (hash & (capacity / ways - 1u)) * ways;
    var result = missing;
    for (var way = 0u; way < ways; way++) {
        let slot = begin + way;
        let entry = directory.entries[start + slot];
        if (entry.row == key && entry.model_generation == params.selector.z &&
            entry.cache_generation == params.selector.w) {
            if (result != missing) {
                return missing;
            }
            result = slot;
        }
    }
    return result;
}

fn valid_capacity(capacity: u32) -> bool {
    return capacity >= ways && (capacity & (capacity - 1u)) == 0u;
}

fn valid_inputs() -> bool {
    let emb = directory.embeddings;
    return directory.model_generation == params.selector.z && directory.cache_generation == params.selector.w &&
        valid_capacity(emb) && emb <= arrayLength(&directory.entries) &&
        emb <= arrayLength(&source) / embedding_words && valid_ple_range(emb);
}

fn find_embedding_location(token: u32) -> PleLocation {
    let slot = lookup(token, 0u, directory.embeddings);
    if (slot == missing) {
        return PleLocation(missing, 0u);
    }
    return PleLocation(0u, slot * embedding_words);
}

fn check_embedding_scales(lane: u32) {}
fn embedding_scales_valid() -> bool { return true; }

fn embedding_bits(location: PleLocation, column: u32) -> u32 {
    return source[location.base + column];
}
)WGSL";

static constexpr const char * qwen4_row_directory_cached_ple = R"WGSL(
fn valid_ple_range(embeddings: u32) -> bool {
    let ple = directory.ple_rows;
    return valid_capacity(ple) && ple <= arrayLength(&directory.entries) - embeddings &&
        ple <= (arrayLength(&source) - embeddings * embedding_words) / ple_payload_words();
}

fn find_ple_location(row: u32) -> PleLocation {
    let slot = lookup(row, directory.embeddings, directory.ple_rows);
    if (slot == missing) {
        return PleLocation(missing, 0u);
    }
    return PleLocation(0u, directory.embeddings * embedding_words + slot * ple_payload_words());
}

fn ple_word(location: PleLocation, offset: u32) -> u32 {
    return source[location.base + offset];
}
)WGSL";

static constexpr const char * qwen4_row_directory_resident_ple = R"WGSL(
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
)WGSL";

static constexpr const char * qwen4_row_directory_cached_embedding_only = R"WGSL(
fn valid_ple_range(embeddings: u32) -> bool {
    return directory.ple_rows == 0u;
}
)WGSL";

static constexpr const char * qwen4_row_directory_resident_embedding = R"WGSL(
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
)WGSL";

static std::string qwen4_row_directory_shader(unsigned shards, bool resident_embedding = false) {
    std::string shader = qwen4_row_directory_common_shader;
    shader += resident_embedding ? qwen4_row_directory_resident_embedding : qwen4_row_directory_cached_embedding;
    if (shards == 0) {
        shader += qwen4_row_directory_cached_ple;
        return shader;
    }

    shader += qwen4_row_directory_resident_ple;
    if (!resident_embedding) {
        shader += qwen4_row_directory_cached_embedding_only;
    }
    std::string extent = "fn ple_shard_extent(shard: u32) -> u32 { switch shard {\n";
    std::string read = "fn ple_word(location: PleLocation, offset: u32) -> u32 { switch location.shard {\n";
    for (unsigned shard = 0; shard < shards; ++shard) {
        const auto index = std::to_string(shard);
        const auto name = "ple_shard_" + index;
        shader += "@group(0) @binding(" + std::to_string(7 + shard) + ") var<storage, read> " + name +
                  ": array<u32>;\n";
        const auto actual_extent = "arrayLength(&" + name + ")";
        if (resident_embedding && shard + 1 == shards) {
            shader += "fn embedding_extent() -> u32 { return " + actual_extent + "; }\n";
            shader += "fn embedding_word(word: u32) -> u32 { return " + name + "[word]; }\n";
            extent += "case " + index + "u: { return min(" + actual_extent + ", embedding_base_words); }\n";
        } else {
            extent += "case " + index + "u: { return " + actual_extent + "; }\n";
        }
        read += "case " + index + "u: { return " + name + "[location.base + offset]; }\n";
    }
    const char * default_case = "default: { return 0u; } } }\n";
    shader += extent + default_case;
    shader += read + default_case;
    return shader;
}
