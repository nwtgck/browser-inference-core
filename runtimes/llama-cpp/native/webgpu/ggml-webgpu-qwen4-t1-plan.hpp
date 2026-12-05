#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace webgpu_qwen4_t1 {

struct epoch {
    uint64_t request;
    uint64_t buffers;
    uint64_t device;
    uint64_t scoped_resources;
    WGPUBuffer arena;
    WGPUBuffer indexed_grid;
    size_t arena_stride;
    size_t arena_slot_size;
    uint32_t submit_size;
    uint8_t iq3s_state;
    uint8_t iq3xxs_state;
    bool may_issue_indexed_grid;

    bool operator==(const epoch &) const = default;
};

// Owned by one backend context. Only admitted, immutable scheduler splits can
// prepare a plan. Token IDs, positions and cache updates live in storage
// buffers filled by the ordinary scheduler before this plan runs.
class plan {
  public:
    explicit plan(const epoch & current) : prepared_epoch(current) {}

    bool matches(const epoch & current) const {
        return prepared_epoch == current;
    }
    bool is_recording() const {
        return state == phase::recording;
    }
    bool is_ready() const {
        return state == phase::ready;
    }
    bool updates_rows() const {
        return set_rows;
    }

    void add(const wgpu::ComputePipeline & pipeline, const wgpu::BindGroup & group, uint32_t x, uint32_t y) {
        if (!is_recording()) {
            return;
        }
        if (dispatches.size() == max_dispatches) {
            reject();
            return;
        }
        try {
            dispatches.push_back({pipeline, group, x, y});
        } catch (const std::bad_alloc &) {
            reject();
        }
    }

    void close_batch(const uint8_t * uniforms, size_t bytes, size_t slots) {
        if (!is_recording()) {
            return;
        }
        const size_t first = batches.empty() ? 0 : batches.back().end_dispatch;
        if (bytes == 0 || dispatches.size() - first != slots || bytes > max_uniform_bytes - parameters.size()) {
            reject();
            return;
        }
        try {
            parameters.insert(parameters.end(), uniforms, uniforms + bytes);
            batches.push_back({dispatches.size(), parameters.size()});
        } catch (const std::bad_alloc &) {
            reject();
        }
    }

    void finish(const epoch & current, bool checked_rows) {
        if (!is_recording()) {
            return;
        }
        if (!matches(current) || batches.empty() || batches.back().end_dispatch != dispatches.size()) {
            reject();
            return;
        }
        set_rows = checked_rows;
        state = phase::ready;
    }

    void reject() {
        state = phase::unsupported;
        decltype(dispatches){}.swap(dispatches);
        decltype(batches){}.swap(batches);
        decltype(parameters){}.swap(parameters);
    }

    template <class Check, class Submit>
    void execute(wgpu::Device & device, wgpu::Queue & queue, const wgpu::Buffer & arena, const Check & check_device,
                 const Submit & submit) const {
        size_t next_dispatch = 0;
        size_t next_byte = 0;
        for (const auto & batch : batches) {
            check_device();
            auto encoder = device.CreateCommandEncoder();
            auto pass = encoder.BeginComputePass();
            for (; next_dispatch < batch.end_dispatch; ++next_dispatch) {
                const auto & entry = dispatches[next_dispatch];
                pass.SetPipeline(entry.pipeline);
                pass.SetBindGroup(0, entry.group);
                pass.DispatchWorkgroups(entry.x, entry.y, 1);
            }
            pass.End();
            auto commands = encoder.Finish();
            queue.WriteBuffer(arena, 0, parameters.data() + next_byte, batch.end_uniform - next_byte);
            submit(commands);
            next_byte = batch.end_uniform;
        }
    }

  private:
    enum class phase { recording, ready, unsupported };

    struct dispatch {
        wgpu::ComputePipeline pipeline;
        wgpu::BindGroup group;
        uint32_t x;
        uint32_t y;
    };

    struct batch_end {
        size_t end_dispatch;
        size_t end_uniform;
    };

    static constexpr size_t max_dispatches = 4096;
    static constexpr size_t max_uniform_bytes = 2 * 1024 * 1024;

    epoch prepared_epoch;
    std::vector<dispatch> dispatches;
    std::vector<batch_end> batches;
    std::vector<uint8_t> parameters;
    phase state = phase::recording;
    bool set_rows = false;
};

} // namespace webgpu_qwen4_t1
