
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
