#pragma once

namespace paired_q6_cases {
using namespace transfer_cases;

static void all(const std::filesystem::path & shaders) {
    constexpr int64_t width = 2048;
    constexpr int64_t vocabulary = 248320;
    Backend gpu(BackendKind::webgpu);
    auto & global = *gpu.context->global_ctx;
    auto & caps = global.capabilities;
    caps.supports_subgroups = true;
    caps.subgroup_size = caps.min_subgroup_size = caps.max_subgroup_size = 32;
    caps.limits.maxBufferSize = caps.limits.maxStorageBufferBindingSize = 512 * 1024 * 1024;
    global.vendor = "apple";
    auto * original = gpu.use_webgpu_buffer_type();
    Memory memory(ggml_init({64 * 1024, nullptr, true}), ggml_free);
    auto * metadata = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q6_K, width, vocabulary);
    const auto select = reinterpret_cast<ggml_webgpu_paired_q6_buft_v1_t>(
        ggml_backend_webgpu_reg_get_proc_address(&gpu.registry, GGML_WEBGPU_PAIRED_Q6_BUFT_V1));
    BICORE_CHECK(select);
    auto * paired = select(original, metadata);
    BICORE_CHECK(paired && paired != original && paired->device == original->device &&
                 ggml_backend_buft_get_alloc_size(paired, metadata) == ggml_nbytes(metadata) &&
                 ggml_backend_dev_supports_buft(&gpu.device, paired));
    Backend other(BackendKind::webgpu);
    other.context->global_ctx->capabilities = caps;
    auto * other_type = other.use_webgpu_buffer_type();
    BICORE_CHECK(ggml_backend_dev_supports_buft(&other.device, other_type));
    BICORE_CHECK(!ggml_backend_dev_supports_buft(&other.device, original));
    BICORE_CHECK(!ggml_backend_dev_supports_buft(&other.device, paired));
    BICORE_CHECK(!select(other_type, metadata));
    const Buffer planning(ggml_backend_buft_alloc_buffer(paired, 0), ggml_backend_buffer_free);
    BICORE_CHECK(planning && !planning->iface.get_tensor && ggml_backend_webgpu_is_paired_q6_buffer(planning.get()));
    auto * recurrent = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q6_K, width, 12288);
    BICORE_CHECK(select(original, recurrent) == paired &&
                 ggml_backend_buft_get_alloc_size(paired, recurrent) == ggml_nbytes(recurrent));
    BICORE_CHECK(!select(original, ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q6_K, width, 12287)));
    const auto full_limit = caps.limits.maxStorageBufferBindingSize;
    caps.limits.maxStorageBufferBindingSize = ggml_nbytes(metadata) - 1;
    BICORE_CHECK(!select(original, metadata) && select(original, recurrent) == paired);
    caps.limits.maxStorageBufferBindingSize = full_limit;

    constexpr size_t padding = 256;
    auto * weight = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q6_K, width, 2051);
    auto * plain_weight = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q6_K, width, 2051);
    const size_t bytes = ggml_nbytes(weight);
    const size_t row_bytes = weight->nb[1];
    constexpr size_t first_view_row = 1023;
    Buffer storage(ggml_backend_buft_alloc_buffer(paired, bytes + 2 * padding), ggml_backend_buffer_free);
    Buffer plain(ggml_backend_buft_alloc_buffer(original, bytes), ggml_backend_buffer_free);
    BICORE_CHECK(storage && plain);
    auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(storage.get()));
    BICORE_CHECK(ggml_backend_tensor_alloc(storage.get(), weight, base + padding) == GGML_STATUS_SUCCESS);
    BICORE_CHECK(ggml_backend_tensor_alloc(plain.get(), plain_weight, ggml_backend_buffer_get_base(plain.get())) ==
                 GGML_STATUS_SUCCESS);
    auto * view = ggml_view_2d(memory.get(), weight, width, 1026, row_bytes, first_view_row * row_bytes);
    BICORE_CHECK(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);

    std::vector<uint8_t> logical(bytes);
    uint32_t rng = 0x50610238u;
    std::generate(logical.begin(), logical.end(), [&] {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return static_cast<uint8_t>(rng >> 24);
    });
    commands = {};
    gpu.backend.iface.set_tensor_async = ggml_backend_webgpu_set_tensor_async;
    ggml_backend_tensor_set_async(&gpu.backend, weight, logical.data(), 0, bytes);
    drain_queue(global.queue.Get());
    const auto & buffer_bytes = ggml_webgpu_tensor_buf(weight).Get()->bytes;
    BICORE_CHECK(commands.writes.size() ==
                 (bytes + paired_q6_storage::staging_bytes - 1) / paired_q6_storage::staging_bytes);
    for (const auto & write : commands.writes) {
        BICORE_CHECK(write.offset >= padding && write.bytes.size() <= paired_q6_storage::staging_bytes &&
                     write.offset + write.bytes.size() <= padding + bytes);
    }
    for (size_t i = 0; i < bytes; i += paired_q6_storage::pair_bytes) {
        constexpr size_t body = paired_q6_storage::body_bytes;
        const auto * gpu_bytes = buffer_bytes.data() + padding + i;
        const auto * gguf_bytes = logical.data() + i;
        BICORE_CHECK(std::memcmp(gpu_bytes, gguf_bytes, body) == 0);
        BICORE_CHECK(std::memcmp(gpu_bytes + body, gguf_bytes + body + 2, body) == 0);
        BICORE_CHECK(std::memcmp(gpu_bytes + 2 * body, gguf_bytes + body, 2) == 0);
        BICORE_CHECK(std::memcmp(gpu_bytes + 2 * body + 2, gguf_bytes + 2 * body + 2, 2) == 0);
    }

    BICORE_CHECK(ggml_backend_buffer_copy_tensor(weight, plain_weight));
    drain_queue(global.queue.Get());
    BICORE_CHECK(std::memcmp(ggml_webgpu_tensor_buf(plain_weight).Get()->bytes.data(), logical.data(), bytes) == 0);
    for (auto & byte : logical) {
        byte ^= 0x5e;
    }
    ggml_backend_tensor_set(plain_weight, logical.data(), 0, bytes);
    BICORE_CHECK(ggml_backend_buffer_copy_tensor(plain_weight, weight));
    constexpr size_t fragment = 207;
    const auto count = ggml_nbytes(view) - fragment - 3;
    std::vector<uint8_t> output(count + 2, 0x4f);
    ggml_backend_tensor_get_request_v1 request{view, output.data() + 1, fragment, 16};
    const auto maps = commands.maps;
    BICORE_CHECK(!ggml_backend_webgpu_try_tensor_get_batch(&request, 1, gpu.context->global_ctx));
    BICORE_CHECK(commands.maps == maps);
    ggml_backend_tensor_get(view, output.data() + 1, fragment, count);
    BICORE_CHECK(
        std::equal(output.begin() + 1, output.end() - 1, logical.begin() + first_view_row * row_bytes + fragment));
    BICORE_CHECK(output.front() == 0x4f && output.back() == 0x4f);
    BICORE_CHECK(global.get_tensor_staging_buf.GetSize() <= paired_q6_storage::staging_bytes);

    // The recorder uses the complete projection shapes without allocating their weights.
    const auto upload_alignment = reinterpret_cast<ggml_webgpu_private_upload_alignment_v1_t>(
        ggml_backend_webgpu_reg_get_proc_address(&gpu.registry, GGML_WEBGPU_PRIVATE_UPLOAD_ALIGNMENT_V1));
    BICORE_CHECK(upload_alignment && upload_alignment(view) == 0);
    for (auto * matrix : {metadata, recurrent}) {
        auto * stock_meta = ggml_dup_tensor(memory.get(), matrix);
        matrix->buffer = storage.get();
        stock_meta->buffer = plain.get();
        BICORE_CHECK(upload_alignment(matrix) == 2 * paired_q6_storage::pair_bytes &&
                     upload_alignment(stock_meta) == 0);
        for (const int64_t columns : {1, 4, 17, 128}) {
            auto * input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, width, columns);
            auto * result = ggml_mul_mat(memory.get(), matrix, input);
            auto packed_context = ggml_webgpu_mat_context(gpu.context, matrix, input, result);
            auto stock_context = ggml_webgpu_mat_context(gpu.context, stock_meta, input, result);
            BICORE_CHECK(packed_context.paired_q6_storage && !stock_context.paired_q6_storage);
            const bool few_vocabulary_columns = matrix == metadata && columns == 4;
            packed_context.q6_few_column_matvec = few_vocabulary_columns;
            stock_context.q6_few_column_matvec = few_vocabulary_columns;
            const bool recurrent_n128 = matrix == recurrent && columns == 128;
            packed_context.supports_qk_paired_n128 = recurrent_n128;
            stock_context.supports_qk_paired_n128 = recurrent_n128;
            packed_context.wg_mem_limit_bytes = caps.limits.maxComputeWorkgroupStorageSize;
            stock_context.wg_mem_limit_bytes = caps.limits.maxComputeWorkgroupStorageSize;
            const auto pipeline = [&](const ggml_webgpu_shader_lib_context & context) {
                return columns <= 4 ? gpu.context->shader_lib->get_mul_mat_vec_pipeline(context, false, true)
                                    : gpu.context->shader_lib->get_mul_mat_fast_pipeline(context, false, true);
            };
            const auto alternative = pipeline(packed_context);
            const auto baseline = pipeline(stock_context);
            BICORE_CHECK(alternative.pipeline && baseline.pipeline &&
                         alternative.pipeline.Get() != baseline.pipeline.Get() &&
                         pipeline(packed_context).pipeline.Get() == alternative.pipeline.Get() &&
                         pipeline(stock_context).pipeline.Get() == baseline.pipeline.Get());
            if (!shaders.empty()) {
                const auto projection = matrix == metadata ? "qwen4-q6-n" : "qwen4-gdn-q6-n";
                const auto name = projection + std::to_string(columns);
                std::ofstream(shaders / (name + "-paired.wgsl")) << alternative.pipeline.Get()->code;
                std::ofstream(shaders / (name + "-stock.wgsl")) << baseline.pipeline.Get()->code;
            }
        }
    }
}

} // namespace paired_q6_cases
