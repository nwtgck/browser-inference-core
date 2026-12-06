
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
