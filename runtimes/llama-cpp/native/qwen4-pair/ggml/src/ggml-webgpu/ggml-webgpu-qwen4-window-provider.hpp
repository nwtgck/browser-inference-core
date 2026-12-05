#pragma once

#include "ggml-webgpu-qwen4-window-contract.hpp"
#include <guarded-plan.hpp>

#include <atomic>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>

namespace qwen4_provider_window {

struct region {
    wgpu::Buffer buffer;
    uint64_t offset = 0, bytes = 0;
};

struct directory_binding {
    wgpu::ComputePipeline pipeline;
    region keys, values;
};

struct phase_binding {
    region activation, logits;
    uint32_t logit_word;
    std::array<uint32_t, 52> lookup_params;
};

// The enclosing provider serializes calls and owns the arena and its undo
// ranges. This object holds bindings strongly, keeps the base selector alive,
// and can't be rearmed until the caller has retired the physical transaction.
class queue_window {
  public:
    enum class submission { rejected, pending, needs_retirement };

    bool prepare(const wgpu::Device & physical, const wgpu::Limits & device_limits, const char * relay_source,
                 const char * greedy_source, uint32_t capacity) {
        if (device || !physical || !capacity || capacity > token_mask + 1 ||
            !device_limits.minStorageBufferOffsetAlignment || device_limits.maxBindingsPerBindGroup < 11 ||
            device_limits.maxStorageBuffersPerShaderStage < 6 || device_limits.maxUniformBufferBindingSize < 208 ||
            device_limits.maxComputeWorkgroupSizeX < 128 || device_limits.maxComputeInvocationsPerWorkgroup < 128 ||
            device_limits.maxComputeWorkgroupStorageSize < 1024 ||
            groups(capacity) > device_limits.maxComputeWorkgroupsPerDimension ||
            std::max<uint64_t>(uint64_t(capacity) * 4, max_steps * slot_words * 4) >
                device_limits.maxStorageBufferBindingSize)
            return false;
        device = physical;
        queue = physical.GetQueue();
        limits = device_limits;
        vocabulary_capacity = capacity;
        if (!queue)
            return false;
        const auto relays = shader(relay_source);
        const auto greedy = shader(greedy_source);
        if (!relays || !greedy)
            return false;
        advance = pipeline(relays, "advance");
        qualify = pipeline(relays, "qualify");
        certify = pipeline(relays, "certify");
        tiles = pipeline(greedy, "following_one");
        choose = pipeline(greedy, "following_two");
        if (!advance || !qualify || !certify || !tiles || !choose)
            return false;

        constexpr auto storage = wgpu::BufferUsage::Storage;
        constexpr auto uniform = wgpu::BufferUsage::Uniform;
        constexpr auto src = wgpu::BufferUsage::CopySrc;
        constexpr auto dst = wgpu::BufferUsage::CopyDst;
        marker = allocate(8, src | dst, "qwen4 window marker source");
        checkpoint = allocate(8, storage | src | dst, "qwen4 window checkpoint");
        captured = allocate(8, src | dst, "qwen4 window retained logits stamp");
        receipts = allocate(max_steps * slot_words * 4, storage | src | dst, "qwen4 window GPU receipts");
        mailbox = allocate(sizeof(wire), dst | wgpu::BufferUsage::MapRead, "qwen4 window terminal mailbox");
        partials = allocate(8 * groups(capacity), storage, "qwen4 window shared greedy tile winners");
        if (!marker || !checkpoint || !captured || !receipts || !mailbox || !partials)
            return false;
        for (auto & step : steps) {
            step.params = allocate(144, uniform | dst, "qwen4 window phase parameters");
            step.lookup_params = allocate(208, storage | uniform | dst, "qwen4 window lookup parameters");
            step.selector = allocate(8, storage | dst, "qwen4 window row selector");
            step.backup = allocate(4, storage | dst, "qwen4 window admitted checkpoint stamp");
            step.lookup = allocate(16, storage | dst, "qwen4 window row lookup receipt");
            step.gate = allocate(16, storage | uniform | src | dst, "qwen4 window graph gate");
            step.progress = allocate(progress_words * 4, storage | dst, "qwen4 window graph progress");
            step.greedy_params = allocate(16, uniform | dst, "qwen4 window greedy parameters");
            step.winner = allocate(8, storage | dst, "qwen4 window greedy result");
            if (!step.params || !step.lookup_params || !step.selector || !step.backup || !step.lookup || !step.gate ||
                !step.progress || !step.greedy_params || !step.winner)
                return false;
        }
        return initialized = true;
    }

    qwen4_gpu_admission::selection_range gate_for(unsigned index) const {
        if (index >= max_steps) return {};
        const auto & step = steps[index];
        return {device.Get(), step.gate, 0, step.progress, 0};
    }

    // Snapshot encodes the caller's checked undo copies but does not submit.
    // Dispatch returns the number of guarded batches actually submitted.
    // On partial failure the caller still owns ordered rollback.
    template <class Snapshot, class Dispatch, class Healthy>
    submission submit(const plan & request, const region & seed, const directory_binding & directory,
                      std::span<const phase_binding> bindings, Snapshot snapshot, Dispatch dispatch, Healthy healthy) {
        if (!initialized || pending || !healthy() || !admissible(request) || request.key.queue != queue.Get() ||
            request.key.transaction <= last_transaction || request.vocabulary > vocabulary_capacity ||
            bindings.size() != request.count || seed.bytes != 8 || !valid(seed, wgpu::BufferUsage::CopySrc))
            return submission::rejected;
        if (request.count && (!directory.pipeline || !valid(directory.keys) || !valid(directory.values) ||
                              directory.keys.buffer.Get() == directory.values.buffer.Get()))
            return submission::rejected;

        std::array<stage_groups, max_steps> resources;
        for (unsigned i = 0; i < request.count; ++i) {
            const auto & binding = bindings[i];
            if (!valid(binding.activation) || !valid(binding.logits) ||
                uint64_t(binding.logit_word) + request.vocabulary > binding.logits.bytes / 4 ||
                binding.activation.buffer.Get() == directory.keys.buffer.Get() ||
                binding.activation.buffer.Get() == directory.values.buffer.Get())
                return submission::rejected;
            const auto & params = binding.lookup_params;
            if (params[0] != request.phases[i].tag || params[1] != request.vocabulary ||
                params[2] != request.key.model_generation || params[3] != request.key.cache_generation ||
                params[10] != 1)
                return submission::rejected;
            resources[i] = bind_stage(steps[i], seed, directory, binding);
            if (!resources[i])
                return submission::rejected;
        }

        auto initial = device.CreateCommandEncoder();
        if (!initial)
            return submission::rejected;
        initial.ClearBuffer(mailbox, 0, sizeof(wire));
        initial.ClearBuffer(receipts, 0, receipts.GetSize());
        if (request.count) {
            for (unsigned i = 0; i < request.count; ++i) {
                const auto & step = steps[i];
                for (const auto & buffer :
                     {step.selector, step.backup, step.lookup, step.gate, step.progress, step.winner}) {
                    initial.ClearBuffer(buffer, 0, buffer.GetSize());
                }
            }
            if (!snapshot(initial))
                return submission::rejected;
            initial.CopyBufferToBuffer(marker, 0, checkpoint, 0, 8);
        }
        const auto checkpoint_command = initial.Finish();
        if (!checkpoint_command || !healthy())
            return submission::rejected;

        last_transaction = request.key.transaction;
        pending = request;
        const std::array<uint32_t, 2> marker_words{uint32_t(last_transaction), uint32_t(last_transaction >> 32)};
        queue.WriteBuffer(marker, 0, marker_words.data(), sizeof(marker_words));
        backup_ordered = request.count != 0;
        queue.Submit(1, &checkpoint_command);
        for (unsigned i = 0; i < request.count; ++i) {
            const auto & step = steps[i];
            const auto & resource = resources[i];
            const auto inputs = parameters(request, i);
            const auto & lookup_params = bindings[i].lookup_params;
            const auto tile_count = groups(request.vocabulary);
            const std::array<uint32_t, 4> argmax{request.vocabulary, tile_count, bindings[i].logit_word,
                                                 request.phases[i].tag};

            auto encoder = device.CreateCommandEncoder();
            if (!encoder || !dispatch_pass(encoder, advance, resource.advance) ||
                !dispatch_pass(encoder, directory.pipeline, resource.lookup) ||
                !dispatch_pass(encoder, qualify, resource.qualify))
                return submission::needs_retirement;
            const auto admission = encoder.Finish();
            if (!admission || !healthy())
                return submission::needs_retirement;
            queue.WriteBuffer(step.params, 0, inputs.data(), sizeof(inputs));
            queue.WriteBuffer(step.lookup_params, 0, lookup_params.data(), sizeof(lookup_params));
            queue.Submit(1, &admission);
            if (dispatch(i, request.phases[i], gate_for(i)) != request.phases[i].batches || !healthy())
                return submission::needs_retirement;

            encoder = device.CreateCommandEncoder();
            if (!encoder || !dispatch_pass(encoder, tiles, resource.tiles, tile_count) ||
                !dispatch_pass(encoder, choose, resource.choose) || !dispatch_pass(encoder, certify, resource.certify))
                return submission::needs_retirement;
            const auto completed = encoder.Finish();
            if (!completed || !healthy())
                return submission::needs_retirement;
            queue.WriteBuffer(step.greedy_params, 0, argmax.data(), sizeof(argmax));
            queue.Submit(1, &completed);
        }

        const auto terminal = device.CreateCommandEncoder();
        if (!terminal)
            return submission::needs_retirement;
        terminal.CopyBufferToBuffer(seed.buffer, seed.offset, mailbox, offsetof(wire, seed), 8);
        terminal.CopyBufferToBuffer(receipts, 0, mailbox, offsetof(wire, steps), receipts.GetSize());
        terminal.CopyBufferToBuffer(marker, 0, mailbox, offsetof(wire, terminal_transaction), 8);
        if (request.count) {
            terminal.CopyBufferToBuffer(checkpoint, 0, mailbox, offsetof(wire, checkpoint_transaction), 8);
        }
        const auto copy = terminal.Finish();
        if (!copy || !healthy())
            return submission::needs_retirement;
        queue.Submit(1, &copy);
        awaiting_map = true;
        return submission::pending;
    }

    template <class Healthy>
    result collect(const identity & current, const wgpu::Instance & instance, uint64_t timeout, Healthy healthy) {
        if (!pending || !awaiting_map || pending->key != current || !healthy())
            return {};
        awaiting_map = false;
        auto mapped = std::make_shared<std::atomic<bool>>(false);
        const auto future = mailbox.MapAsync(wgpu::MapMode::Read, 0, sizeof(wire), wgpu::CallbackMode::AllowSpontaneous,
                                             [mapped](wgpu::MapAsyncStatus status, wgpu::StringView) {
                                                 mapped->store(status == wgpu::MapAsyncStatus::Success);
                                             });
        if (instance.WaitAny(future, timeout) != wgpu::WaitStatus::Success) {
            mailbox.Unmap();
            return {};
        }
        if (!mapped->load())
            return {};
        wire observed{};
        const auto read = mailbox.ReadMappedRange(0, &observed, sizeof(observed));
        mailbox.Unmap();
        if (read != wgpu::Status::Success || !healthy())
            return {};
        const auto certified = verify(*pending, current, observed);
        backup_confirmed = certified.checkpoint;
        return certified;
    }

    // The live owner calls this only after it has adopted the certified result
    // or ordered restoration. The transaction counter is never reset here.
    bool retire(const identity & current) {
        if (!owns(current))
            return false;
        pending.reset();
        awaiting_map = false;
        backup_ordered = false;
        backup_confirmed = false;
        return true;
    }

    bool checkpoint_ordered(const identity & issued) const {
        return owns(issued) && backup_ordered;
    }

    bool checkpoint_confirmed(const identity & issued) const {
        return owns(issued) && backup_confirmed;
    }

    bool encode_capture_stamp(const identity & issued, const wgpu::CommandEncoder & encoder) const {
        if (!checkpoint_confirmed(issued))
            return false;
        encoder.CopyBufferToBuffer(marker, 0, captured, 0, 8);
        return true;
    }

    const wgpu::Buffer & capture_stamp() const {
        return captured;
    }

    bool owns(const identity & issued) const {
        return pending && pending->key == issued;
    }

    bool idle() const {
        return initialized && !pending;
    }

  private:
    struct stage_buffers {
        wgpu::Buffer params, lookup_params, selector, backup, lookup, gate, progress, greedy_params, winner;
    };
    struct stage_groups {
        wgpu::BindGroup advance, lookup, qualify, tiles, choose, certify;
        explicit operator bool() const {
            return advance && lookup && qualify && tiles && choose && certify;
        }
    };

    static uint32_t groups(uint32_t vocab) {
        return (vocab + 1023) / 1024;
    }

    bool valid(const region & range, wgpu::BufferUsage extra = {}) const {
        const wgpu::BufferUsage usage = wgpu::BufferUsage::Storage | extra;
        return range.buffer && (range.buffer.GetUsage() & usage) == usage && range.bytes && range.bytes % 4 == 0 &&
               range.offset % limits.minStorageBufferOffsetAlignment == 0 &&
               range.bytes <= limits.maxStorageBufferBindingSize && range.offset <= range.buffer.GetSize() &&
               range.bytes <= range.buffer.GetSize() - range.offset;
    }

    wgpu::Buffer allocate(uint64_t bytes, wgpu::BufferUsage usage, const char * label) const {
        if (bytes > limits.maxBufferSize)
            return {};
        wgpu::BufferDescriptor desc{};
        desc.label = label;
        desc.size = bytes;
        desc.usage = usage;
        return device.CreateBuffer(&desc);
    }

    wgpu::ShaderModule shader(const char * code) const {
        wgpu::ShaderSourceWGSL source{};
        source.code = code;
        wgpu::ShaderModuleDescriptor desc{};
        desc.nextInChain = &source;
        return device.CreateShaderModule(&desc);
    }

    wgpu::ComputePipeline pipeline(const wgpu::ShaderModule & module, const char * entry_point) const {
        wgpu::ComputePipelineDescriptor desc{};
        desc.compute.module = module;
        desc.compute.entryPoint = entry_point;
        return device.CreateComputePipeline(&desc);
    }

    static wgpu::BindGroupEntry entry(unsigned slot, const region & r) {
        wgpu::BindGroupEntry result{};
        result.binding = slot;
        result.buffer = r.buffer;
        result.offset = r.offset;
        result.size = r.bytes;
        return result;
    }

    static wgpu::BindGroupEntry entry(unsigned slot, const wgpu::Buffer & buffer) {
        return entry(slot, {buffer, 0, buffer.GetSize()});
    }

    wgpu::BindGroup bind(const wgpu::ComputePipeline & pipeline,
                         std::initializer_list<wgpu::BindGroupEntry> entries) const {
        wgpu::BindGroupDescriptor desc{};
        desc.layout = pipeline.GetBindGroupLayout(0);
        desc.entryCount = entries.size();
        desc.entries = entries.begin();
        return device.CreateBindGroup(&desc);
    }

    stage_groups bind_stage(const stage_buffers & step, const region & base, const directory_binding & directory,
                            const phase_binding & binding) const {
        return {
            bind(advance, {entry(0, step.params), entry(1, base), entry(2, receipts), entry(3, checkpoint),
                           entry(4, step.lookup_params), entry(5, step.selector), entry(6, step.backup)}),
            bind(directory.pipeline, {entry(0, step.selector), entry(1, directory.keys), entry(2, directory.values),
                                      entry(3, binding.activation), entry(4, step.lookup_params), entry(5, step.lookup),
                                      entry(6, step.backup)}),
            bind(qualify, {entry(0, step.params), entry(5, step.selector), entry(7, step.lookup), entry(8, step.gate)}),
            bind(tiles,
                 {entry(0, binding.logits), entry(1, partials), entry(3, step.greedy_params), entry(4, step.gate)}),
            bind(choose,
                 {entry(1, partials), entry(2, step.winner), entry(3, step.greedy_params), entry(4, step.gate)}),
            bind(certify, {entry(0, step.params), entry(2, receipts), entry(5, step.selector), entry(7, step.lookup),
                           entry(8, step.gate), entry(9, step.progress), entry(10, step.winner)}),
        };
    }

    static bool dispatch_pass(const wgpu::CommandEncoder & encoder, const wgpu::ComputePipeline & pipeline,
                              const wgpu::BindGroup & group, uint32_t count = 1) {
        const auto pass = encoder.BeginComputePass();
        if (!pass)
            return false;
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, group);
        pass.DispatchWorkgroups(count);
        pass.End();
        return true;
    }

    wgpu::Device device;
    wgpu::Queue queue;
    wgpu::Limits limits{};
    uint32_t vocabulary_capacity = 0;
    bool initialized = false, awaiting_map = false, backup_ordered = false, backup_confirmed = false;
    uint64_t last_transaction = 0;
    std::optional<plan> pending;
    wgpu::ComputePipeline advance, qualify, certify, tiles, choose;
    wgpu::Buffer marker, checkpoint, captured, receipts, mailbox, partials;
    std::array<stage_buffers, max_steps> steps;
};

} // namespace qwen4_provider_window
