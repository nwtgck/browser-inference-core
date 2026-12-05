#pragma once

namespace qwen4_hc_storage_cases {

using namespace transfer_cases;

static void all() {
    constexpr size_t width = 8192;
    constexpr size_t rows = 260;
    constexpr size_t row_bytes = width * 2;
    constexpr size_t band_bytes = 4 * row_bytes;
    constexpr size_t padding = 256;
    Backend gpu(BackendKind::webgpu);
    auto & global = gpu.context->global_ctx;
    auto & caps = global->capabilities;
    caps.supports_subgroups = true;
    caps.limits.maxBufferSize = caps.limits.maxStorageBufferBindingSize = 16 << 20;
    // Exercise the production allocator using this recorder's device. The
    // registry's single-device buffer type is already used by the Q6 fixture.
    gpu.type.iface.get_name = ggml_backend_webgpu_buffer_type_get_name;
    gpu.type.iface.alloc_buffer = ggml_backend_webgpu_buffer_type_alloc_buffer;
    gpu.type.iface.get_max_size = ggml_backend_webgpu_buffer_type_get_max_size;
    auto * original = &gpu.type;
    const auto lookup = [&](const char * name) {
        return ggml_backend_webgpu_reg_get_proc_address(&gpu.registry, name);
    };
    const auto select = reinterpret_cast<ggml_webgpu_qwen4_hc_buft_v1_t>(lookup(GGML_WEBGPU_QWEN4_HC_BUFT_V1));
    const auto granularity =
        reinterpret_cast<ggml_webgpu_private_upload_alignment_v1_t>(lookup(GGML_WEBGPU_PRIVATE_UPLOAD_ALIGNMENT_V1));
    BICORE_CHECK(select && granularity);
    Memory memory(ggml_init({16384, nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_2d(memory.get(), GGML_TYPE_BF16, width, rows);
    auto * interleaved = select(original, weight);
    BICORE_CHECK(interleaved && interleaved != original);
    BICORE_CHECK(ggml_backend_webgpu_device_supports_buft(&gpu.device, interleaved));
    BICORE_CHECK(ggml_backend_buft_get_alloc_size(interleaved, weight) == row_bytes * rows);
    BICORE_CHECK(!select(original, ggml_new_tensor_2d(memory.get(), GGML_TYPE_F16, width, rows)));
    BICORE_CHECK(!select(original, ggml_new_tensor_2d(memory.get(), GGML_TYPE_BF16, width, rows - 4)));
    caps.supports_subgroup_matrix = true;
    BICORE_CHECK(!select(original, weight));
    caps.supports_subgroup_matrix = false;
    caps.supports_subgroups = false;
    BICORE_CHECK(!select(original, weight));
    caps.supports_subgroups = true;
    caps.limits.maxStorageBufferBindingSize = ggml_nbytes(weight) - 1;
    BICORE_CHECK(!select(original, weight));
    caps.limits.maxStorageBufferBindingSize = 16 << 20;

    const Buffer buffer(ggml_backend_buft_alloc_buffer(interleaved, ggml_nbytes(weight) + 2 * padding),
                        ggml_backend_buffer_free);
    auto * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
    BICORE_CHECK(ggml_backend_tensor_alloc(buffer.get(), weight, base + padding) == GGML_STATUS_SUCCESS);
    BICORE_CHECK(granularity(weight) == band_bytes);
    auto * view = ggml_view_2d(memory.get(), weight, width, 3, row_bytes, 3 * row_bytes);
    auto * input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, width, 1);
    BICORE_CHECK(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS && granularity(view) == 0);
    BICORE_CHECK(ggml_backend_dev_supports_op(&gpu.device, ggml_mul_mat(memory.get(), weight, input)));
    BICORE_CHECK(!ggml_backend_dev_supports_op(&gpu.device, ggml_mul_mat(memory.get(), view, input)));

    auto * physical = ggml_webgpu_tensor_buf(weight).Get();
    std::fill(physical->bytes.begin(), physical->bytes.end(), 0xc9);
    std::vector<uint8_t> logical(2 * band_bytes);
    for (size_t i = 0; i < logical.size(); ++i) {
        logical[i] = static_cast<uint8_t>(i ^ (i >> 8));
    }
    commands = {};
    gpu.backend.iface.set_tensor_async = ggml_backend_webgpu_set_tensor_async;
    ggml_backend_tensor_set_async(&gpu.backend, weight, logical.data(), 0, logical.size());
    drain_queue(global->queue.Get());
    BICORE_CHECK(commands.writes.size() == 2);
    for (size_t band = 0; band < 2; ++band) {
        BICORE_CHECK(commands.writes[band].offset == padding + band * band_bytes);
        BICORE_CHECK(commands.writes[band].bytes.size() == band_bytes);
        for (size_t row = 0; row < 4; ++row) {
            for (size_t word = 0; word < width / 2; ++word) {
                const auto * source = logical.data() + band * band_bytes + row * row_bytes + word * 4;
                const auto * packed = physical->bytes.data() + padding + band * band_bytes + (word * 4 + row) * 4;
                BICORE_CHECK(std::memcmp(source, packed, 4) == 0);
            }
        }
    }
    BICORE_CHECK(physical->bytes[padding - 1] == 0xc9 && physical->bytes[padding + logical.size()] == 0xc9);
    std::array<uint8_t, 13> bytes{};
    ggml_backend_tensor_get_async(&gpu.backend, view, bytes.data(), row_bytes - 3, bytes.size());
    BICORE_CHECK(std::equal(bytes.begin(), bytes.end(), logical.begin() + band_bytes - 3));
    BICORE_CHECK(global->get_tensor_staging_buf.GetSize() == band_bytes);

    // Assert the real byte-mask dispatch ranges around the discontinuous
    // logical boundary. The recorder observes commands without running WGSL.
    ggml_webgpu_init_memset_pipeline(global);
    ggml_webgpu_create_buffer(global->device, global->memset_params_buf, WEBGPU_PARAMS_BUF_SIZE_BYTES,
                              wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform, "memset_params_buf");
    std::vector<std::pair<size_t, size_t>> masks;
    commands = {};
    commands.on_direct_dispatch = [&](const WGPUBindGroupImpl & group) {
        BICORE_CHECK(group.bindings.size() == 2 && group.bindings[0].buffer == physical);
        const auto & params = group.bindings[1];
        std::array<uint32_t, 2> range;
        std::memcpy(range.data(), params.buffer->bytes.data() + params.offset, sizeof(range));
        masks.emplace_back(group.bindings[0].offset + range[0] - padding, range[1]);
    };
    ggml_backend_tensor_set_async(&gpu.backend, view, bytes.data(), row_bytes - 3, bytes.size());
    ggml_backend_tensor_memset(view, 0x9a, row_bytes - 1, 7);
    drain_queue(global->queue.Get());
    commands.on_direct_dispatch = {};
    const std::vector<std::pair<size_t, size_t>> expected{
        {band_bytes - 3, 3}, {band_bytes + 32, 2}, {band_bytes - 1, 1}, {band_bytes, 4}, {band_bytes + 16, 2},
    };
    BICORE_CHECK(masks == expected);
}

} // namespace qwen4_hc_storage_cases
