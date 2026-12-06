#pragma once

#include <string>

extern const char * wgsl_qwen4_compact_proposal_entries;
extern const char * wgsl_qwen4_compact_shader;
extern const char * wgsl_qwen4_compact_following_entries;
extern const char * wgsl_qwen4_exact;
extern const char * wgsl_qwen4_exact_scatter;
extern const char * wgsl_qwen4_window_retention;
extern const char * wgsl_qwen4_window_shader;

std::string qwen4_row_directory_shader(unsigned shards, bool resident_embedding);
