#pragma once

namespace argsort_buffer_size_cases {

struct Case {
    uint32_t elements, picks, rows, index_width, workgroup;
    uint32_t max_invocations = 1024, max_x = 1024, storage = 32768;
    bool top_k = true;
    ggml_sort_order order = GGML_SORT_ORDER_DESC;
};

static void binding_spans(const Case & c, size_t offset, uint32_t alignment, const std::filesystem::path & shaders) {
    auto ctx = recording_context();
    ctx->batch_compute_passes = false;
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxComputeInvocationsPerWorkgroup = c.max_invocations;
    limits.maxComputeWorkgroupSizeX = c.max_x;
    limits.maxComputeWorkgroupStorageSize = c.storage;
    limits.maxComputeWorkgroupsPerDimension = 4096;
    limits.minStorageBufferOffsetAlignment = alignment;
    ggml_backend_webgpu_device_context device_context{ctx->global_ctx, "argsort", "buffer size"};
    ggml_backend_device device{};
    device.context = &device_context;
    ggml_backend_buffer_type buffer_type{};
    buffer_type.device = &device;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(ggml_init({ggml_tensor_overhead() * 3, nullptr, true}),
                                                            &ggml_free);
    auto * src = ggml_new_tensor_3d(mem.get(), GGML_TYPE_F32, c.elements, c.rows, 2);
    // Source row strides must not be confused with the compact output indices.
    src->nb[1] += 12;
    src->nb[2] = src->nb[1] * c.rows + 20;
    src->nb[3] = src->nb[2] * 2;
    auto * dst = c.top_k ? ggml_top_k(mem.get(), src, c.picks) : ggml_argsort(mem.get(), src, c.order);
    commands = {};
    const auto pipelines_before = created;
    const auto allocation = ggml_backend_webgpu_buffer_type_get_alloc_size(&buffer_type, dst);
    const size_t expected = size_t(c.index_width) * c.rows * 2 * sizeof(int32_t) * 2 + alignment;
    BICORE_CHECK(allocation == expected && allocation >= ggml_nbytes(dst));
    BICORE_CHECK(created == pipelines_before && commands.buffers_created == 0 && commands.submissions == 0 &&
                 commands.maps == 0 && commands.writes.empty());

    const std::array<ggml_tensor *, 2> tensors{src, dst};
    std::vector<ggml_backend_webgpu_buffer_context> backing;
    backing.reserve(tensors.size());
    std::array<ggml_backend_buffer, 2> buffers{};
    for (size_t i = 0; i < tensors.size(); ++i) {
        backing.emplace_back(wgpu::Buffer::Acquire(new WGPUBufferImpl), "argsort exact allocation", ctx->global_ctx);
        buffers[i].context = &backing.back();
        buffers[i].size = offset + (i == 0 ? ggml_nbytes(src) : allocation);
        backing.back().buffer.Get()->logical_size = buffers[i].size;
        tensors[i]->buffer = &buffers[i];
        tensors[i]->data = reinterpret_cast<void *>(uintptr_t(webgpu_ptr_base) + offset);
    }
    ggml_webgpu_shader_lib_context factory{};
    factory.src0 = src;
    factory.dst = dst;
    factory.max_wg_size = std::min(c.max_invocations, c.max_x);
    factory.wg_mem_limit_bytes = c.storage;
    const auto pipeline = ctx->shader_lib->get_argsort_pipeline(factory);
    BICORE_CHECK(static_cast<ggml_webgpu_generic_shader_decisions *>(pipeline.context.get())->wg_size == c.workgroup);

    ctx->bind_group_cache.begin_graph(0);
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->batch_compute_passes = true;
    ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
    const auto encoded = ggml_webgpu_argsort(ctx, src, dst);
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass.End();
#endif
    ctx->bind_group_cache.end_graph();
    ctx->param_arena.flush(ctx->global_ctx->queue);
    const auto finished = ctx->active_command_encoder.Finish();
    ctx->global_ctx->queue.Submit(1, &finished);
    drain_queue(ctx->global_ctx->queue.Get());
    BICORE_CHECK(commands.executed == encoded.num_kernels);
    BICORE_CHECK(encoded.num_kernels == ctx->bind_group_cache.slots.size());
    const uint32_t rows = c.rows * 2;
    const uint32_t tiles = (c.elements + c.workgroup - 1) / c.workgroup;
    uint32_t length = std::min(c.workgroup, c.picks);
    size_t stage = 0;
    for (const auto & slot : ctx->bind_group_cache.slots) {
        const bool first = stage == 0;
        const bool final = stage + 1 == encoded.num_kernels;
        const bool input_tmp = (encoded.num_kernels - 1 - stage) % 2 == 0;
        const auto & dispatch = commands.dispatches[stage++];
        const uint32_t groups_per_row = first ? tiles : (c.index_width + 2 * length - 1) / (2 * length);
        const uint32_t logical_groups = groups_per_row * rows;
        BICORE_CHECK(dispatch.x * dispatch.y >= logical_groups &&
                     dispatch.x * dispatch.y < logical_groups + dispatch.x);
        for (size_t i = 0; i + 1 < slot.bindings.size(); ++i) {
            const auto & binding = slot.bindings[i];
            const auto capacity = binding.buffer.GetSize();
            BICORE_CHECK(binding.offset <= capacity && binding.size <= capacity - binding.offset);
            BICORE_CHECK(binding.offset % alignment == 0 && binding.size % sizeof(uint32_t) == 0);
        }
        const size_t dst_start = offset & ~(size_t(alignment) - 1);
        const size_t idx_bytes = size_t(c.index_width) * rows * sizeof(uint32_t);
        const size_t tmp_start = GGML_PAD(offset + idx_bytes, alignment);
        const size_t dst_span = idx_bytes + offset - dst_start;
        auto index_span = [&](const auto & binding, bool temporary) {
            BICORE_CHECK(binding.buffer.Get() == backing[1].buffer.Get());
            BICORE_CHECK(binding.offset == (temporary ? tmp_start : dst_start));
            BICORE_CHECK(binding.size == (temporary ? idx_bytes : dst_span));
        };
        index_span(slot.bindings[1], first ? !input_tmp : input_tmp);
        if (!first) {
            const auto & input = slot.bindings[1];
            const auto & output = slot.bindings[2];
            index_span(output, !input_tmp);
            BICORE_CHECK(input.offset + input.size <= output.offset || output.offset + output.size <= input.offset);
        }
        const auto & uniform = slot.bindings.back();
        const auto & params = uniform.buffer.Get()->bytes;
        const size_t uniform_size = (first ? 15 : 19) * sizeof(uint32_t);
        BICORE_CHECK(uniform.offset + uniform_size <= params.size());
        std::array<uint32_t, 19> words{};
        std::memcpy(words.data(), params.data() + uniform.offset, uniform_size);
        const uint32_t offset_elements = (offset - dst_start) / sizeof(uint32_t);
        BICORE_CHECK(words[0] == offset_elements);
        const std::array source{uint32_t(src->nb[1] / 4), uint32_t(src->nb[2] / 4), uint32_t(src->nb[3] / 4)};
        BICORE_CHECK(std::equal(source.begin(), source.end(), words.begin() + (first ? 2 : 3)));
        if (first) {
            const std::array expected_params{c.index_width,
                                             c.index_width * c.rows,
                                             c.index_width * rows,
                                             c.elements,
                                             c.rows,
                                             2u,
                                             c.index_width,
                                             length,
                                             tiles,
                                             rows};
            BICORE_CHECK(words[1] == (input_tmp ? offset_elements : 0));
            BICORE_CHECK(std::equal(expected_params.begin(), expected_params.end(), words.begin() + 5));
        } else {
            const uint32_t out = final ? c.picks : c.index_width;
            const std::array expected_params{c.index_width,
                                             c.index_width * c.rows,
                                             c.index_width * rows,
                                             out,
                                             out * c.rows,
                                             out * rows,
                                             c.index_width,
                                             c.rows,
                                             2u,
                                             out,
                                             length,
                                             groups_per_row,
                                             rows};
            BICORE_CHECK(words[1] == (input_tmp ? 0 : offset_elements) &&
                         words[2] == (input_tmp ? offset_elements : 0));
            BICORE_CHECK(std::equal(expected_params.begin(), expected_params.end(), words.begin() + 6));
            length *= 2;
        }
    }
    if (encoded.num_kernels > 1 && offset == 0 && alignment == 256) {
        const auto merge = ctx->shader_lib->get_argsort_merge_pipeline(factory);
        BICORE_CHECK(commands.dispatches.back().pipeline == merge.pipeline.Get()->id);
        const auto name = "argsort-merge-" + std::to_string(std::min(factory.max_wg_size, 512u)) + "-order-" +
                          std::to_string(c.order) + ".wgsl";
        std::ofstream output(shaders / name);
        output << merge.pipeline.Get()->code;
        BICORE_CHECK(bool(output));
    }
}

static void allocated_buffer_size() {
    auto ctx = recording_context();
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.maxComputeWorkgroupsPerDimension = 4096;
    limits.minStorageBufferOffsetAlignment = 256;
    limits.maxBufferSize = 1024 * 1024;
    ggml_backend_webgpu_device_context device_context{ctx->global_ctx, "argsort", "buffer size"};
    ggml_backend_device device{};
    device.context = &device_context;
    ggml_backend_buffer_type type{};
    type.device = &device;
    type.iface.alloc_buffer = ggml_backend_webgpu_buffer_type_alloc_buffer;
    type.iface.get_alignment = ggml_backend_webgpu_buffer_type_get_alignment;
    type.iface.get_max_size = ggml_backend_webgpu_buffer_type_get_max_size;
    type.iface.get_alloc_size = ggml_backend_webgpu_buffer_type_get_alloc_size;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> mem(ggml_init({ggml_tensor_overhead() * 3, nullptr, true}),
                                                            &ggml_free);
    auto * src = ggml_new_tensor_1d(mem.get(), GGML_TYPE_F32, 1088);
    auto * dst = ggml_top_k(mem.get(), src, 512);
    std::array tensors{src, dst};
    commands = {};
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> allocation(
        ggml_backend_buft_alloc_buffer_n(&type, tensors.data(), tensors.size()), ggml_backend_buffer_free);
    BICORE_CHECK(allocation && src->buffer == allocation.get() && dst->buffer == allocation.get());
    BICORE_CHECK(commands.buffers_created == 1);
    BICORE_CHECK(ggml_webgpu_tensor_buf(dst).GetSize() == 4352 + 4864);
    BICORE_CHECK(ggml_webgpu_tensor_offset(src) == 0 && ggml_webgpu_tensor_offset(dst) == 4352);
    ctx->bind_group_cache.begin_graph(0);
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->batch_compute_passes = true;
    ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
#endif
    (void)ggml_webgpu_argsort(ctx, src, dst);
#ifndef GGML_WEBGPU_GPU_PROFILE
    ctx->active_compute_pass.End();
#endif
    ctx->bind_group_cache.end_graph();
    for (const auto & slot : ctx->bind_group_cache.slots) {
        const auto & input = slot.bindings.front();
        for (size_t i = 1; i + 1 < slot.bindings.size(); ++i) {
            const auto & index = slot.bindings[i];
            BICORE_CHECK(input.buffer.Get() == index.buffer.Get());
            BICORE_CHECK(input.offset + input.size <= index.offset);
            BICORE_CHECK(index.offset + index.size <= ggml_webgpu_tensor_buf(dst).GetSize());
        }
    }
}

static void integer_bounds() {
    // These are metadata-only tests; no oversized GPU allocation or dispatch.
    const auto layout = ggml_webgpu_argsort_first_stage_layout(UINT32_MAX, 512, 1024, true);
    BICORE_CHECK(layout.tiles == 4194304 && layout.block_size == 512 && layout.index_width == 2147483648u);
    auto ctx = recording_context();
    auto & limits = ctx->global_ctx->capabilities.limits;
    limits.maxComputeInvocationsPerWorkgroup = limits.maxComputeWorkgroupSizeX = 1024;
    limits.maxComputeWorkgroupStorageSize = 32768;
    limits.minStorageBufferOffsetAlignment = 256;
    ggml_backend_webgpu_device_context device_context{ctx->global_ctx, "argsort", "overflow"};
    ggml_backend_device device{};
    device.context = &device_context;
    ggml_backend_buffer_type buffer_type{};
    buffer_type.device = &device;
    ggml_tensor src{}, dst{};
    src.type = GGML_TYPE_F32;
    dst.type = GGML_TYPE_I32;
    dst.op = GGML_OP_TOP_K;
    dst.src[0] = &src;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        src.ne[d] = dst.ne[d] = 1;
        src.nb[d] = dst.nb[d] = sizeof(uint32_t);
    }
    for (uint64_t extent : {uint64_t(SIZE_MAX / 4) + 1, uint64_t(SIZE_MAX / 8)}) {
        src.ne[0] = dst.ne[0] = int64_t(extent);
        bool rejected = false;
        try {
            (void)ggml_backend_webgpu_buffer_type_get_alloc_size(&buffer_type, &dst);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        BICORE_CHECK(rejected);
    }
    if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
        // A width that cannot reach the u32 encoder retains a conservative
        // full-width reservation, without truncating it into a smaller one.
        src.ne[0] = int64_t(UINT32_MAX) + 1;
        dst.ne[0] = 512;
        const auto bytes = ggml_backend_webgpu_buffer_type_get_alloc_size(&buffer_type, &dst);
        BICORE_CHECK(bytes == uint64_t(8) * (uint64_t(UINT32_MAX) + 1) + 256);
    }
    // Empty outputs are skipped by graph execution, but allocation still runs.
    // Preserve the prior full-width reservation for K=0 and alignment-only
    // reservation when any source extent is zero.
    for (const auto shape : {std::array<int64_t, 3>{0, 0, 3}, {1088, 512, 0}, {1088, 0, 3}}) {
        src.ne[0] = shape[0];
        dst.ne[0] = shape[1];
        src.ne[1] = dst.ne[1] = shape[2];
        const auto bytes = ggml_backend_webgpu_buffer_type_get_alloc_size(&buffer_type, &dst);
        BICORE_CHECK(bytes == size_t(shape[0] * shape[2]) * 8 + 256);
    }
}

static void all(const std::filesystem::path & shaders) {
    constexpr Case cases[] = {
        {128, 8, 3, 8, 128},
        {129, 64, 3, 64, 1024},
        {1024, 512, 3, 512, 1024},
        {1025, 512, 3, 513, 1024},
        {1088, 512, 128, 576, 1024},
        {1537, 512, 3, 1024, 1024},
        {16384, 512, 128, 8192, 1024},
        {1537, 1537, 3, 1537, 1024},
        {1537, 1537, 3, 1537, 1024, 1024, 1024, 32768, false, GGML_SORT_ORDER_ASC},
        {1088, 512, 3, 1088, 512, 1024, 600},
        {1088, 512, 3, 1088, 512, 600, 1024},
        {1088, 64, 3, 320, 256, 1024, 1024, 2047},
        {1088, 64, 3, 192, 512, 1024, 1024, 2048},
        {1088, 512, 3, 576, 1024, 1024, 1024, 8191},
        {1088, 512, 3, 576, 1024, 1024, 1024, 8192},
        {1088, 64, 3, 320, 256, 1024, 384, 2047},
        {1088, 1088, 3, 1088, 256, 1024, 384, 2047, false, GGML_SORT_ORDER_ASC},
    };
    for (const auto & c : cases) {
        for (uint32_t alignment : {4u, 256u, 512u}) {
            for (size_t offset : {size_t(0), size_t(alignment - 4), size_t(alignment + 4)})
                binding_spans(c, offset, alignment, shaders);
        }
    }
    integer_bounds();
    allocated_buffer_size();
    std::cout << "argsort compact allocation and encoded binding spans passed\n";
}

} // namespace argsort_buffer_size_cases
