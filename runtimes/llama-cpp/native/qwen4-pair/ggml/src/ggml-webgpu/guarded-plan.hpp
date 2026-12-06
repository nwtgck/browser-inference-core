#pragma once

#include <webgpu/webgpu_cpp.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#ifdef GGML_WEBGPU_QWEN4_T1_BULK
#include "ggml-webgpu-qwen4-bulk-commands.hpp"
#endif

namespace qwen4_gpu_admission {

struct selection_range {
    WGPUDevice owner;
    wgpu::Buffer buffer;
    uint64_t offset;
    wgpu::Buffer completion{};
    uint64_t completion_offset = 0;
};

struct launch {
    wgpu::ComputePipeline pipeline;
    wgpu::BindGroup group;
    uint32_t x;
    uint32_t y;
    wgpu::Buffer indirect;
    uint64_t indirect_offset;
};

struct batch_end {
    size_t dispatch;
    size_t uniform;
};

inline constexpr char launch_gate_wgsl[] = R"wgsl(
struct Selection {
    selected_token: u32,
    stamped_id: u32,
    found_rows_mask: u32,
    ready: u32,
}
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> guarded_args: array<u32>;
@group(0) @binding(2) var<uniform> selection: Selection;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let word = gid.x;
    let count = arrayLength(&guarded_args);
    if (word < count) {
        var value = 0u;
        if (selection.ready == 1u) {
            let first_word = arrayLength(&source) - count;
            value = source[first_word + word];
        }
        guarded_args[word] = value;
    }
}
)wgsl";

class packet {
  public:
    // All GPU ranges are checked before touching the queue. The selector range is
    // owned by the caller's device and is written on this same queue before execute.
    // Its ready word remains fixed for the lifetime of the GPU transaction.
    static std::optional<packet> prepare(const wgpu::Device & device, const wgpu::Queue & queue,
                                         const wgpu::Limits & limits, const selection_range & selection,
                                         const wgpu::Buffer & arena, std::span<const launch> launches,
                                         std::span<const batch_end> batches, std::span<const uint8_t> uniforms) {
        if (!device || !queue || device.Get() != selection.owner || device.GetQueue().Get() != queue.Get() ||
            !selection.buffer || !arena || arena.Get() == selection.buffer.Get() ||
            !has_usage(selection.buffer, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform) ||
            !has_usage(arena, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform) ||
            !limits.minUniformBufferOffsetAlignment || selection.offset % limits.minUniformBufferOffsetAlignment ||
            !contains(selection.buffer.GetSize(), selection.offset, selection_size) ||
            selection.offset % sizeof(uint32_t) || limits.maxUniformBufferBindingSize < selection_size ||
            !limits.minStorageBufferOffsetAlignment || limits.minStorageBufferOffsetAlignment % sizeof(uint32_t) ||
            limits.maxComputeWorkgroupSizeX < gate_width || limits.maxComputeInvocationsPerWorkgroup < gate_width ||
            limits.maxStorageBuffersPerShaderStage < 2 || limits.maxUniformBuffersPerShaderStage < 1 ||
            limits.maxBindGroups < 1 || limits.maxBindingsPerBindGroup < 3 || launches.empty() || batches.empty() ||
            launches.size() > max_dispatches || uniforms.size() > max_uniform_bytes ||
            batches.back().dispatch != launches.size() || batches.back().uniform != uniforms.size()) {
            return std::nullopt;
        }
        batch_end previous{};
        for (const auto & batch : batches) {
            if (batch.dispatch <= previous.dispatch || batch.dispatch > launches.size() ||
                batch.uniform <= previous.uniform || batch.uniform > uniforms.size() ||
                (batch.uniform - previous.uniform) % sizeof(uint32_t) ||
                batch.uniform - previous.uniform > arena.GetSize()) {
                return std::nullopt;
            }
            previous = batch;
        }
        if (selection.completion) {
            if (selection.completion.Get() == selection.buffer.Get() || selection.completion.Get() == arena.Get() ||
                !has_usage(selection.buffer, wgpu::BufferUsage::CopySrc) ||
                !has_usage(selection.completion, wgpu::BufferUsage::CopyDst) ||
                selection.completion_offset % sizeof(uint32_t) ||
                !contains(selection.completion.GetSize(), selection.completion_offset,
                          batches.size() * sizeof(uint32_t))) {
                return std::nullopt;
            }
        } else if (selection.completion_offset != 0) {
            return std::nullopt;
        }
        std::vector<std::array<uint32_t, 3>> fixed;
        std::vector<binding_range> live(launches.size());
        std::vector<uint64_t> offsets(launches.size());
        bool has_indirect = false;
        for (size_t i = 0; i < launches.size(); ++i) {
            const auto & item = launches[i];
            if (!item.pipeline || !item.group) {
                return std::nullopt;
            }
            if (!item.indirect) {
                if (!item.x || !item.y || item.x > limits.maxComputeWorkgroupsPerDimension ||
                    item.y > limits.maxComputeWorkgroupsPerDimension || item.indirect_offset) {
                    return std::nullopt;
                }
                offsets[i] = fixed.size() * grid_size;
                fixed.push_back({item.x, item.y, 1});
                continue;
            }
            has_indirect = true;
            const uint64_t local = item.indirect_offset % limits.minStorageBufferOffsetAlignment;
            const uint64_t aligned = item.indirect_offset - local;
            if (item.x || item.y || item.indirect.Get() == selection.buffer.Get() ||
                item.indirect.Get() == arena.Get() || item.indirect.Get() == selection.completion.Get() ||
                item.indirect_offset % sizeof(uint32_t) ||
                !has_usage(item.indirect, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect) ||
                !contains(item.indirect.GetSize(), aligned, local + grid_size) ||
                local + grid_size > limits.maxStorageBufferBindingSize) {
                return std::nullopt;
            }
            live[i] = {item.indirect, aligned, local + grid_size};
        }
        const uint64_t fixed_size = fixed.size() * grid_size;
        const auto fixed_groups = uint32_t((fixed.size() * 3 + gate_width - 1) / gate_width);
        if (fixed_groups > limits.maxComputeWorkgroupsPerDimension ||
            (has_indirect && (!limits.maxComputeWorkgroupsPerDimension || grid_size > limits.maxBufferSize ||
                              grid_size > limits.maxStorageBufferBindingSize)) ||
            fixed_size > limits.maxBufferSize || fixed_size > limits.maxStorageBufferBindingSize) {
            return std::nullopt;
        }

        packet result;
        result.device = device;
        result.queue = queue;
        result.arena = arena;
        if (selection.completion) {
            result.stamp_source = selection.buffer;
            result.stamp_offset = selection.offset + sizeof(uint32_t);
            result.completion = selection.completion;
            result.completion_offset = selection.completion_offset;
        }
        result.launches.assign(launches.begin(), launches.end());
        result.batches.assign(batches.begin(), batches.end());
        result.uniforms.assign(uniforms.begin(), uniforms.end());
        result.offsets = std::move(offsets);
        result.fixed_groups = fixed_groups;
        result.gate = create_gate(device);
        if (!result.gate) {
            return std::nullopt;
        }
        const auto layout = result.gate.GetBindGroupLayout(0);
        if (!layout) {
            return std::nullopt;
        }
        if (fixed_groups) {
            result.template_args =
                make_buffer(device, fixed_size, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst,
                            "Qwen4 immutable workgroup grids");
            result.fixed_args =
                make_buffer(device, fixed_size, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect,
                            "Qwen4 guarded fixed workgroup grids");
            if (!result.template_args || !result.fixed_args) {
                return std::nullopt;
            }
            result.fixed_group = bind(device, layout, {result.template_args, 0, fixed_size},
                                      {result.fixed_args, 0, fixed_size}, selection);
            if (!result.fixed_group) {
                return std::nullopt;
            }
        }
        if (has_indirect) {
            result.live_args = make_buffer(device, grid_size, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect,
                                           "Qwen4 guarded dynamic workgroup grid");
            if (!result.live_args) {
                return std::nullopt;
            }
            result.live_groups.resize(live.size());
            for (size_t i = 0; i < live.size(); ++i) {
                if (live[i].buffer) {
                    result.live_groups[i] = bind(device, layout, live[i], {result.live_args, 0, grid_size}, selection);
                    if (!result.live_groups[i]) {
                        return std::nullopt;
                    }
                }
            }
        }
        result.fixed_grids = std::move(fixed);
        return result;
    }

    template <class Check> bool seal(const Check & check_device) {
        if (sealed || launches.empty()) {
            return false;
        }
        std::vector<wgpu::CommandBuffer> finished;
        finished.reserve(batches.size());
        size_t next_dispatch = 0;
#ifdef GGML_WEBGPU_QWEN4_T1_BULK
        bulk_registration bulk{register_bulk()};
#endif
        for (const auto & batch : batches) {
            check_device();
            wgpu::CommandBuffer commands;
#ifdef GGML_WEBGPU_QWEN4_T1_BULK
            if (bulk.id) {
                auto cursor = next_dispatch;
                commands = encode_batch(batch, finished.size(), cursor, bulk.id);
                if (commands) {
                    next_dispatch = cursor;
                } else {
                    // Discard the partial encoder before retrying this unsubmitted batch.
                    bulk.release();
                    check_device();
                }
            }
#endif
            if (!commands) {
                commands = encode_batch(batch, finished.size(), next_dispatch);
            }
            if (!commands) {
                return false;
            }
            finished.push_back(std::move(commands));
        }
        sealed_commands = std::move(finished);
        sealed = true;
        decltype(launches){}.swap(launches);
        decltype(offsets){}.swap(offsets);
        decltype(live_groups){}.swap(live_groups);
        return true;
    }

    bool complete(uint32_t submitted) const { return submitted == batches.size(); }

    // No selector readback. Gate the original GPU packet on the same queue.
    // A live argument is copied after all preceding producers and in its own
    // pass, so a stale nonzero grid cannot launch a persistent write on a miss.
    template <class Check> uint32_t execute(const Check & check_device) const {
        if (fixed_groups) {
            check_device();
            queue.WriteBuffer(template_args, 0, fixed_grids.data(), fixed_grids.size() * grid_size);
        }
        size_t next_dispatch = 0;
        size_t next_uniform = 0;
        uint32_t submitted = 0;
        for (const auto & batch : batches) {
            check_device();
            auto commands = sealed ? sealed_commands[submitted] : encode_batch(batch, submitted, next_dispatch);
            if (!commands) {
                return submitted;
            }
            queue.WriteBuffer(arena, 0, uniforms.data() + next_uniform, batch.uniform - next_uniform);
            queue.Submit(1, &commands);
            ++submitted;
            next_uniform = batch.uniform;
        }
        return submitted;
    }

  private:
    struct binding_range {
        wgpu::Buffer buffer;
        uint64_t offset;
        uint64_t size;
    };

    static constexpr uint64_t grid_size = 3 * sizeof(uint32_t);
    static constexpr uint64_t selection_size = 4 * sizeof(uint32_t);
    static constexpr uint32_t gate_width = 64;
    static constexpr size_t max_dispatches = 4096;
    static constexpr size_t max_uniform_bytes = 2 * 1024 * 1024;

#ifdef GGML_WEBGPU_QWEN4_T1_BULK
    struct bulk_registration {
        uint32_t id;
        explicit bulk_registration(uint32_t id) : id(id) {}
        bulk_registration(const bulk_registration &) = delete;
        bulk_registration & operator=(const bulk_registration &) = delete;
        ~bulk_registration() {
            release();
        }

        void release() {
            if (id) {
                lcb_qwen4_t1_bulk_release(id);
                id = 0;
            }
        }
    };

    uint32_t register_bulk() const {
        try {
            std::vector<webgpu_qwen4_bulk::command> transfer;
            transfer.reserve(launches.size());
            for (size_t i = 0; i < launches.size(); ++i) {
                const auto & item = launches[i];
                auto args = item.indirect ? live_args.Get() : fixed_args.Get();
                transfer.push_back({item.pipeline.Get(), item.group.Get(), 0, 0, args, offsets[i]});
            }
            return lcb_qwen4_t1_bulk_register(device.Get(), transfer.data(), uint32_t(transfer.size()));
        } catch (const std::bad_alloc &) {
            return 0;
        }
    }
#endif

    wgpu::CommandBuffer encode_batch(const batch_end & batch, size_t index, size_t & next_dispatch,
                                     uint32_t bulk_id = 0) const {
#ifndef GGML_WEBGPU_QWEN4_T1_BULK
        (void)bulk_id;
#endif
        auto encoder = device.CreateCommandEncoder();
        if (!encoder) {
            return {};
        }
        if (next_dispatch == 0 && fixed_groups) {
            encode_gate(encoder, fixed_group, fixed_groups);
        }
        wgpu::ComputePassEncoder pass;
        for (; next_dispatch < batch.dispatch; ++next_dispatch) {
            const auto & item = launches[next_dispatch];
            if (item.indirect) {
                if (pass) {
                    pass.End();
                    pass = nullptr;
                }
                encode_gate(encoder, live_groups[next_dispatch], 1);
            }
            if (!pass) {
                pass = encoder.BeginComputePass();
            }
#ifdef GGML_WEBGPU_QWEN4_T1_BULK
            if (bulk_id) {
                // Each live grid needs its own gate pass before its consumer.
                size_t last = next_dispatch + 1;
                while (last < batch.dispatch && !launches[last].indirect) {
                    ++last;
                }
                if (!lcb_qwen4_t1_bulk_encode(bulk_id, pass.Get(), uint32_t(next_dispatch),
                                              uint32_t(last - next_dispatch))) {
                    return {};
                }
                next_dispatch = last - 1;
                continue;
            }
#endif
            pass.SetPipeline(item.pipeline);
            pass.SetBindGroup(0, item.group);
            pass.DispatchWorkgroupsIndirect(item.indirect ? live_args : fixed_args, offsets[next_dispatch]);
        }
        pass.End();
        if (completion) {
            // This command buffer alone records its stamp after its GPU work.
            const auto slot = completion_offset + uint64_t(index) * sizeof(uint32_t);
            encoder.CopyBufferToBuffer(stamp_source, stamp_offset, completion, slot, sizeof(uint32_t));
        }
        return encoder.Finish();
    }

    static bool has_usage(const wgpu::Buffer & buffer, wgpu::BufferUsage usage) {
        return (buffer.GetUsage() & usage) == usage;
    }

    static bool contains(uint64_t total, uint64_t offset, uint64_t size) {
        return offset <= total && size <= total - offset;
    }

    static wgpu::Buffer make_buffer(const wgpu::Device & device, uint64_t size, wgpu::BufferUsage usage,
                                    const char * label) {
        wgpu::BufferDescriptor desc{};
        desc.label = label;
        desc.size = size;
        desc.usage = usage;
        return device.CreateBuffer(&desc);
    }

    static wgpu::ComputePipeline create_gate(const wgpu::Device & device) {
        wgpu::ShaderSourceWGSL source{};
        source.code = launch_gate_wgsl;
        wgpu::ShaderModuleDescriptor desc{};
        desc.nextInChain = &source;
        auto module = device.CreateShaderModule(&desc);
        if (!module) {
            return {};
        }
        wgpu::ComputePipelineDescriptor pipeline{};
        pipeline.label = "Qwen4 selector-gated launch";
        pipeline.compute.module = module;
        pipeline.compute.entryPoint = "main";
        return device.CreateComputePipeline(&pipeline);
    }

    static wgpu::BindGroup bind(const wgpu::Device & device, const wgpu::BindGroupLayout & layout,
                                const binding_range & source, const binding_range & target,
                                const selection_range & selection) {
        const std::array ranges{source, target, binding_range{selection.buffer, selection.offset, selection_size}};
        std::array<wgpu::BindGroupEntry, ranges.size()> entries{};
        for (uint32_t index = 0; index < ranges.size(); ++index) {
            const auto & range = ranges[index];
            entries[index].binding = index;
            entries[index].buffer = range.buffer;
            entries[index].offset = range.offset;
            entries[index].size = range.size;
        }
        wgpu::BindGroupDescriptor desc{};
        desc.layout = layout;
        desc.entryCount = entries.size();
        desc.entries = entries.data();
        return device.CreateBindGroup(&desc);
    }

    void encode_gate(const wgpu::CommandEncoder & encoder, const wgpu::BindGroup & group, uint32_t groups) const {
        auto pass = encoder.BeginComputePass();
        pass.SetPipeline(gate);
        pass.SetBindGroup(0, group);
        pass.DispatchWorkgroups(groups, 1, 1);
        pass.End();
    }

    wgpu::Device device;
    wgpu::Queue queue;
    wgpu::Buffer arena;
    wgpu::Buffer stamp_source, completion;
    uint64_t stamp_offset = 0, completion_offset = 0;
    wgpu::ComputePipeline gate;
    wgpu::Buffer template_args, fixed_args, live_args;
    wgpu::BindGroup fixed_group;
    std::vector<wgpu::BindGroup> live_groups;
    std::vector<launch> launches;
    std::vector<batch_end> batches;
    std::vector<uint8_t> uniforms;
    std::vector<uint64_t> offsets;
    std::vector<std::array<uint32_t, 3>> fixed_grids;
    std::vector<wgpu::CommandBuffer> sealed_commands;
    uint32_t fixed_groups = 0;
    bool sealed = false;
};

} // namespace qwen4_gpu_admission
