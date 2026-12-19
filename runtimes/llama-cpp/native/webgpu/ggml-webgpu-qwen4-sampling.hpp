#pragma once

#include "ggml-webgpu-qwen4-sampling-ranker.hpp"

// Included by the provider after its device and checked-allocation helpers.
// The context owns this object and one immutable snapshot of its last row.
struct ggml_webgpu_qwen4_sampling {
    using ranker_type = ggml_webgpu_qwen4_sampling_detail::compact_ranker;

    webgpu_context context;
    const void * owner;
    uint64_t device_epoch;
    uint32_t capacity;
    ranker_type ranker;
    wgpu::Buffer snapshot, marker;
    uint64_t completed_generation = 0;
    uint64_t read_sequence = 0;
    uint32_t output_count = 0;

    bool matches(const void * requested) const {
        const auto & global = *context->global_ctx;
        return owner == requested && global.optional_device && global.optional_device->control.healthy() &&
               device_epoch == global.optional_device->generation;
    }

    wgpu::Buffer buffer(const char * label, uint64_t bytes, wgpu::BufferUsage usage) const {
        wgpu::BufferDescriptor desc;
        desc.label = label;
        desc.size = bytes;
        desc.usage = usage;
        return context->global_ctx->device.CreateBuffer(&desc);
    }

    template <class Read> bool map(const wgpu::Buffer & staging, size_t bytes, Read read) const {
        const auto & global = *context->global_ctx;
        auto status = std::make_shared<wgpu::MapAsyncStatus>(wgpu::MapAsyncStatus::Error);
        const auto future =
            staging.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::AllowSpontaneous,
                             [status](wgpu::MapAsyncStatus value, wgpu::StringView) { *status = value; });
        if (global.instance.WaitAny(future, WEBGPU_RUNTIME_WAIT_TIMEOUT_NS) != wgpu::WaitStatus::Success) {
            staging.Unmap();
            return false;
        }
        if (*status != wgpu::MapAsyncStatus::Success)
            return false;
        const bool ok = read();
        staging.Unmap();
        return ok;
    }

    bool compact(const void * requested, const ggml_tensor * logits, uint64_t generation,
                 ggml_webgpu_qwen4_sampling_entry * entries) {
        using namespace webgpu_checked_tensor_binding;
        if (!logits || !entries || logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) ||
            ggml_nrows(logits) != 1 || logits->ne[0] <= 0 || uint64_t(logits->ne[0]) > capacity)
            return false;
        auto & global = *context->global_ctx;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (!matches(requested) || !generation || generation <= completed_generation)
            return false;
        std::array<buffer_facts, 1> facts{};
        binding source;
        if (!get_binding(context, logits, facts, source) ||
            !bool(source.buffer.GetUsage() & wgpu::BufferUsage::CopySrc)) {
            return false;
        }
        const uint64_t offset = source.offset + uint64_t(source.element_offset) * 4;
        const uint32_t vocab = uint32_t(logits->ne[0]);
        if (!ranker.submit(global.device, global.queue, source.buffer, offset, source.offset, snapshot, vocab,
                           generation)) {
            return false;
        }
        completed_generation = 0;
        std::array<uint32_t, ranker_type::packet_words> packet{};
        const uint32_t count = std::min<uint32_t>(vocab, GGML_WEBGPU_QWEN4_COMPACT_COUNT);
        if (!map(ranker.staging(), sizeof(packet),
                 [&] {
                     return ranker.staging().ReadMappedRange(0, packet.data(), sizeof(packet)) == wgpu::Status::Success;
                 }) ||
            packet[0] != uint32_t(generation) || packet[1] != uint32_t(generation >> 32) || packet[2] != count ||
            packet[3] != 1 || !matches(requested))
            return false;
        auto previous = UINT32_MAX;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t id = packet[4 + 2 * i];
            const uint32_t bits = packet[5 + 2 * i];
            const uint32_t magnitude = bits & 0x7fffffffu;
            const uint32_t order =
                magnitude == 0 ? 0x80000000u : bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
            if (id >= vocab || magnitude >= 0x7f800000u || order >= previous)
                return false;
            entries[i] = {id, bits};
            previous = order;
        }
        output_count = vocab;
        completed_generation = generation;
        return true;
    }

    bool read(const void * requested, uint64_t generation, float * destination, size_t bytes) {
        auto & global = *context->global_ctx;
        std::lock_guard<std::recursive_mutex> lock(global.mutex);
        if (!matches(requested) || !generation || generation != completed_generation || !destination ||
            bytes != output_count * sizeof(float) || read_sequence == UINT64_MAX)
            return false;
        const size_t marker_offset = (bytes + 7) & ~size_t(7);
        const size_t transfer_bytes = marker_offset + sizeof(uint64_t);
        auto staging = global.get_tensor_staging_buf;
        if (!staging || staging.GetSize() < transfer_bytes) {
            staging = buffer("Qwen4 compact raw mailbox", transfer_bytes,
                             wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead);
        }
        const auto encoder = global.device.CreateCommandEncoder();
        if (!staging || !encoder)
            return false;
        encoder.CopyBufferToBuffer(snapshot, 0, staging, 0, bytes);
        encoder.CopyBufferToBuffer(marker, 0, staging, marker_offset, sizeof(uint64_t));
        const auto command = encoder.Finish();
        if (!command)
            return false;
        const uint64_t stamp = ++read_sequence;
        global.queue.WriteBuffer(marker, 0, &stamp, sizeof(stamp));
        global.queue.Submit(1, &command);
        return map(staging, transfer_bytes, [&] {
            uint64_t actual = 0;
            return staging.ReadMappedRange(marker_offset, &actual, sizeof(actual)) == wgpu::Status::Success &&
                   actual == stamp && staging.ReadMappedRange(0, destination, bytes) == wgpu::Status::Success;
        });
    }

    bool completed(const void * requested, uint64_t generation) const {
        std::lock_guard<std::recursive_mutex> lock(context->global_ctx->mutex);
        return generation && generation == completed_generation && matches(requested);
    }
};

static ggml_webgpu_qwen4_sampling * ggml_webgpu_create_qwen4_sampling(ggml_backend_t backend, const void * owner,
                                                                      uint32_t capacity) {
    if (!backend || backend->iface.get_name != ggml_backend_webgpu_name || !backend->context || !owner || !capacity ||
        capacity > 248320)
        return nullptr;
    const auto context = static_cast<ggml_backend_webgpu_context *>(backend->context)->webgpu_ctx;
    if (!context || !context->global_ctx || !context->global_ctx->optional_device)
        return nullptr;
    auto & global = *context->global_ctx;
    std::lock_guard<std::recursive_mutex> lock(global.mutex);
    auto attempt = ggml_webgpu_checked_create(global, [&]() -> std::unique_ptr<ggml_webgpu_qwen4_sampling> {
        auto state = std::unique_ptr<ggml_webgpu_qwen4_sampling>(new ggml_webgpu_qwen4_sampling{
            context,
            owner,
            global.optional_device->generation,
            capacity,
            {},
            {},
            {},
        });
        const auto usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
        state->snapshot = state->buffer("Qwen4 compact saved logits", uint64_t(capacity) * sizeof(float), usage);
        state->marker = state->buffer("Qwen4 compact raw marker", sizeof(uint64_t), usage);
        if (!state->snapshot || !state->marker || !state->ranker.prepare(global.device, capacity))
            return nullptr;
        return state;
    });
    if (attempt.outcome != ggml_webgpu_optional::Outcome::ready || attempt.host_exception || !attempt.pipeline ||
        !attempt.pipeline->matches(owner))
        return nullptr;
    return attempt.pipeline.release();
}

static const ggml_webgpu_qwen4_sampling_v1 * ggml_webgpu_qwen4_sampling_api() {
    static const ggml_webgpu_qwen4_sampling_v1 functions{
        ggml_webgpu_create_qwen4_sampling,
        +[](ggml_webgpu_qwen4_sampling * state) { delete state; },
        +[](ggml_webgpu_qwen4_sampling * state, const void * owner, const ggml_tensor * logits, uint64_t generation,
            ggml_webgpu_qwen4_sampling_entry * entries) {
            return state && state->compact(owner, logits, generation, entries);
        },
        +[](ggml_webgpu_qwen4_sampling * state, const void * owner, uint64_t generation, float * destination,
            size_t bytes) { return state && state->read(owner, generation, destination, bytes); },
        +[](ggml_webgpu_qwen4_sampling * state, const void * owner, uint64_t generation) {
            return state && state->completed(owner, generation);
        },
    };
    return &functions;
}
