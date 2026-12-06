#include "ggml-webgpu-qwen4-shaders.h"
#include "ggml-webgpu-qwen4-embedded-shaders.hpp"

std::string qwen4_row_directory_shader(unsigned shards, bool resident_embedding) {
    std::string shader = wgsl_qwen4_row_directory_common_shader;
    shader +=
        resident_embedding ? wgsl_qwen4_row_directory_resident_embedding : wgsl_qwen4_row_directory_cached_embedding;
    if (shards == 0) {
        shader += wgsl_qwen4_row_directory_cached_ple;
        return shader;
    }

    shader += wgsl_qwen4_row_directory_resident_ple;
    if (!resident_embedding) {
        shader += wgsl_qwen4_row_directory_cached_embedding_only;
    }
    std::string extent = "fn ple_shard_extent(shard: u32) -> u32 { switch shard {\n";
    std::string read = "fn ple_word(location: PleLocation, offset: u32) -> u32 { switch location.shard {\n";
    for (unsigned shard = 0; shard < shards; ++shard) {
        const auto index = std::to_string(shard);
        const auto name = "ple_shard_" + index;
        shader +=
            "@group(0) @binding(" + std::to_string(7 + shard) + ") var<storage, read> " + name + ": array<u32>;\n";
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
