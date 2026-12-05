#pragma once

#include "ggml-webgpu-qwen4-compact-wgsl.inc"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace qwen4_exact_greedy {

class compact_ranker {
  public:
    static constexpr size_t count_limit = GGML_WEBGPU_QWEN4_COMPACT_COUNT;
    static constexpr size_t packet_words = 4 + count_limit * 2;
    static constexpr size_t packet_bytes = packet_words * sizeof(uint32_t);

    bool prepare(const wgpu::Device & device, uint32_t capacity) {
        wgpu::Limits limits;
        const auto groups = tile_count(capacity);
        if (device.GetLimits(&limits) != wgpu::Status::Success || !limits.minUniformBufferOffsetAlignment ||
            limits.maxComputeInvocationsPerWorkgroup < 128 || limits.maxComputeWorkgroupSizeX < 128 ||
            limits.maxComputeWorkgroupStorageSize < 256 * 8 + 1024 * 4 || limits.maxStorageBuffersPerShaderStage < 5 ||
            groups > limits.maxComputeWorkgroupsPerDimension) {
            return false;
        }
        const uint64_t full_bytes = uint64_t(groups) * list_width * 8;
        if (full_bytes > limits.maxStorageBufferBindingSize || full_bytes > limits.maxBufferSize)
            return false;
        const auto alignment = limits.minUniformBufferOffsetAlignment;
        uniform_stride = ((sizeof(uniform) + alignment - 1) / alignment) * alignment;
        uniforms_cpu.resize(max_passes * uniform_stride / sizeof(uint32_t));
        auto make = [&device](const char * label, uint64_t size, wgpu::BufferUsage usage) {
            wgpu::BufferDescriptor desc;
            desc.label = label;
            desc.size = size;
            desc.usage = usage;
            return device.CreateBuffer(&desc);
        };
        lists[0] = make("Qwen4 compact ranked tiles", full_bytes, wgpu::BufferUsage::Storage);
        lists[1] = make("Qwen4 compact merge scratch", uint64_t(group_count(groups)) * list_width * 8,
                        wgpu::BufferUsage::Storage);
        invalid = make("Qwen4 compact nonfinite flag", 4, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);
        maxima = make("Qwen4 compact tile maxima", groups * 4, wgpu::BufferUsage::Storage);
        cutoff = make("Qwen4 compact cutoff", 4, wgpu::BufferUsage::Storage);
        params = make("Qwen4 compact uniforms", max_passes * uniform_stride,
                      wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst);
        packet = make("Qwen4 compact result", packet_bytes,
                      wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst);
        mailbox =
            make("Qwen4 compact logits mailbox", packet_bytes, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead);
        if (!lists[0] || !lists[1] || !invalid || !maxima || !cutoff || !params || !packet || !mailbox)
            return false;
        ordinary = create_pipelines(device, qwen4_compact_shader, false);
        return bool(ordinary);
    }

    bool prepare_following(const wgpu::Device & device) {
        if (following)
            return true;
        wgpu::Limits limits;
        if (!ordinary || device.GetLimits(&limits) != wgpu::Status::Success ||
            limits.maxUniformBuffersPerShaderStage < 2 || limits.maxBindingsPerBindGroup < 9)
            return false;

        // The ordinary ranker never compiles or binds the guarded entries.
        const std::string source = std::string(qwen4_compact_shader) + qwen4_compact_following_entries;
        following = create_pipelines(device, source.c_str(), true);
        return bool(following);
    }

    void discard_following() {
        following = {};
    }

    bool submit(const wgpu::Device & device, const wgpu::Queue & queue, const wgpu::Buffer & logits, uint64_t offset,
                uint64_t aligned_base, const wgpu::Buffer & snapshot, uint32_t vocab, uint64_t tag) {
        const auto encoder = device.CreateCommandEncoder();
        if (!encoder)
            return false;
        // Preserve the exact row for public raw getters and other samplers.
        encoder.CopyBufferToBuffer(logits, offset, snapshot, 0, uint64_t(vocab) * sizeof(float));
        const auto slots = encode(device, encoder, logits, offset, aligned_base, vocab, tag, mailbox, 0, false);
        if (!slots)
            return false;
        const auto command = encoder.Finish();
        if (!command)
            return false;
        upload(queue, slots);
        queue.Submit(1, &command);
        return true;
    }

    size_t encode(const wgpu::Device & device, const wgpu::CommandEncoder & encoder, const wgpu::Buffer & logits,
                  uint64_t offset, uint64_t aligned_base, uint32_t vocab, uint64_t tag, const wgpu::Buffer & terminal,
                  size_t packet_offset, bool clear_packet, const wgpu::Buffer * admission = nullptr,
                  uint32_t selector_tag = 0) {
        const auto & kernels = admission ? following : ordinary;
        if (admission && (!kernels || !*admission || !selector_tag || admission->GetSize() < 16 ||
                          (admission->GetUsage() & wgpu::BufferUsage::Uniform) == wgpu::BufferUsage::None))
            return 0;
        uint32_t groups = tile_count(vocab);
        const uint64_t raw_bytes = uint64_t(vocab) * sizeof(float);
        if (!groups || uint64_t(groups) * list_width * 8 > lists[0].GetSize())
            return 0;
        const uint64_t local = offset - aligned_base;

        struct dispatch {
            wgpu::ComputePipeline pipeline;
            wgpu::BindGroup group;
            uint32_t size;
        };
        std::array<dispatch, max_passes> steps{};
        size_t used = 0;
        const auto global_row = bind_entry(0, logits, aligned_base, local + raw_bytes);
        auto append = [&](wgpu::ComputePipeline pipeline, uint32_t workgroups,
                          std::array<wgpu::BindGroupEntry, 7> entries, size_t count) {
            if (used == steps.size())
                return false;
            const uint64_t at = used * uniform_stride;
            const uniform values{
                vocab, uint32_t(local / 4), groups, uint32_t(tag), uint32_t(tag >> 32), selector_tag, 0, 0,
            };
            std::copy(values.begin(), values.end(), uniforms_cpu.begin() + at / sizeof(uint32_t));
            entries[count++] = bind_entry(4, params, at, sizeof(uniform));
            if (admission)
                entries[count++] = bind_entry(8, *admission, 0, 16);
            wgpu::BindGroupDescriptor desc;
            desc.layout = pipeline.GetBindGroupLayout(0);
            desc.entryCount = count;
            desc.entries = entries.data();
            auto group = device.CreateBindGroup(&desc);
            if (!group)
                return false;
            steps[used++] = {pipeline, group, workgroups};
            return true;
        };
        if (groups > count_limit &&
            (!append(kernels.bounds, groups, {global_row, whole(3, invalid), whole(6, maxima)}, 3) ||
             !append(kernels.cutoff, 1, {whole(6, maxima), whole(7, cutoff)}, 2)))
            return 0;
        if (!append(kernels.tiles, groups,
                    {global_row, whole(2, lists[0]), whole(3, invalid), whole(6, maxima), whole(7, cutoff)}, 5)) {
            return 0;
        }
        size_t active = 0;
        while (groups > 1) {
            const auto next = group_count(groups);
            if (!append(kernels.merge, next, {whole(1, lists[active]), whole(2, lists[1 - active])}, 2))
                return 0;
            active = 1 - active;
            groups = next;
        }
        if (!append(kernels.pack, 1, {global_row, whole(1, lists[active]), whole(3, invalid), whole(5, packet)}, 4))
            return 0;

        // A dropped pack must not copy a previous packet into a staged receipt.
        if (clear_packet)
            encoder.ClearBuffer(packet, 0, packet_bytes);
        encoder.ClearBuffer(invalid, 0, 4);
        const auto pass = encoder.BeginComputePass();
        if (!pass)
            return 0;
        for (size_t i = 0; i < used; ++i) {
            pass.SetPipeline(steps[i].pipeline);
            pass.SetBindGroup(0, steps[i].group);
            pass.DispatchWorkgroups(steps[i].size);
        }
        pass.End();
        encoder.CopyBufferToBuffer(packet, 0, terminal, packet_offset, packet_bytes);
        return used;
    }

    void upload(const wgpu::Queue & queue, size_t used) {
        queue.WriteBuffer(params, 0, uniforms_cpu.data(), used * uniform_stride);
    }

    const wgpu::Buffer & staging() const {
        return mailbox;
    }

  private:
    struct pipelines {
        wgpu::ComputePipeline bounds, cutoff, tiles, merge, pack;
        explicit operator bool() const {
            return bounds && cutoff && tiles && merge && pack;
        }
    };

    static pipelines create_pipelines(const wgpu::Device & device, const char * text, bool guarded) {
        wgpu::ShaderSourceWGSL code;
        code.code = text;
        wgpu::ShaderModuleDescriptor source;
        source.nextInChain = &code;
        const auto module = device.CreateShaderModule(&source);
        if (!module)
            return {};

        auto pipeline = [&device, &module](const char * label, const char * name) {
            wgpu::ComputePipelineDescriptor desc;
            desc.label = label;
            desc.compute.module = module;
            desc.compute.entryPoint = name;
            return device.CreateComputePipeline(&desc);
        };
        if (guarded) {
            return {pipeline("Qwen4 compact following tile bounds", "following_tile_bounds"),
                    pipeline("Qwen4 compact following choose cutoff", "following_select_cutoff"),
                    pipeline("Qwen4 compact following sort tiles", "following_tiles"),
                    pipeline("Qwen4 compact following merge ranked lists", "following_merge"),
                    pipeline("Qwen4 compact following pack top candidates", "following_pack")};
        }
        return {pipeline("Qwen4 compact tile bounds", "tile_bounds"),
                pipeline("Qwen4 compact choose cutoff", "select_cutoff"), pipeline("Qwen4 compact sort tiles", "tiles"),
                pipeline("Qwen4 compact merge ranked lists", "merge"),
                pipeline("Qwen4 compact pack top candidates", "pack")};
    }

    static constexpr uint32_t tile_width = 256;
    static constexpr uint32_t list_width = 64;
    static constexpr uint32_t fan_in = 4;
    static constexpr size_t max_passes = 9;
    using uniform = std::array<uint32_t, 8>;

    static uint32_t tile_count(uint32_t n) {
        return (n + tile_width - 1) / tile_width;
    }
    static uint32_t group_count(uint32_t n) {
        return (n + fan_in - 1) / fan_in;
    }

    static wgpu::BindGroupEntry bind_entry(uint32_t binding, const wgpu::Buffer & buffer, uint64_t offset,
                                           uint64_t size) {
        wgpu::BindGroupEntry entry;
        entry.binding = binding;
        entry.buffer = buffer;
        entry.offset = offset;
        entry.size = size;
        return entry;
    }

    static wgpu::BindGroupEntry whole(uint32_t binding, const wgpu::Buffer & buffer) {
        return bind_entry(binding, buffer, 0, buffer.GetSize());
    }

    uint64_t uniform_stride = 0;
    std::vector<uint32_t> uniforms_cpu;
    wgpu::Buffer lists[2], invalid, maxima, cutoff, params, packet, mailbox;
    pipelines ordinary, following;
};

} // namespace qwen4_exact_greedy
