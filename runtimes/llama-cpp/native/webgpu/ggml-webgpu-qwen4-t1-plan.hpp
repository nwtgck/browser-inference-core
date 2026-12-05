#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#ifdef GGML_WEBGPU_QWEN4_T1_BULK
extern "C" uint32_t lcb_qwen4_t1_bulk_register(WGPUDevice device, const void * commands, uint32_t count);
extern "C" int lcb_qwen4_t1_bulk_encode(uint32_t id, WGPUComputePassEncoder pass, uint32_t first, uint32_t count);
extern "C" void lcb_qwen4_t1_bulk_release(uint32_t id);
#endif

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
#ifdef GGML_WEBGPU_QWEN4_T1_BULK
    plan(const plan &) = delete;
    plan & operator=(const plan &) = delete;
    ~plan() {
        release_bulk();
    }
#endif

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
        retain({pipeline, group, x, y, {}, 0});
    }

    void add_indirect(const wgpu::ComputePipeline & pipeline, const wgpu::BindGroup & group, const wgpu::Buffer & args,
                      uint64_t offset) {
        if (!is_recording()) {
            return;
        }
        const uint64_t size = args ? args.GetSize() : 0;
        constexpr uint64_t argument_size = 3 * sizeof(uint32_t);
        if (!args || (args.GetUsage() & wgpu::BufferUsage::Indirect) == wgpu::BufferUsage::None ||
            offset % sizeof(uint32_t) != 0 || offset > size || size - offset < argument_size) {
            reject();
            return;
        }
        retain({pipeline, group, 0, 0, args, offset});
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
#ifdef GGML_WEBGPU_QWEN4_T1_BULK
        release_bulk();
#endif
        state = phase::unsupported;
        decltype(dispatches){}.swap(dispatches);
        decltype(batches){}.swap(batches);
        decltype(parameters){}.swap(parameters);
    }

#ifdef GGML_WEBGPU_QWEN4_T1_BULK
    // Called once at the end of a successfully recorded graph, after finish()
    // checked the same epoch used by the C++ plan. Failure keeps that plan ready.
    void prepare_bulk(const void * owner, const wgpu::Device & device) {
        if (!is_ready() || bulk_attempted) {
            return;
        }
        bulk_attempted = true;
        try {
            std::vector<bulk_command> transfer;
            transfer.reserve(dispatches.size());
            for (const auto & entry : dispatches) {
                transfer.push_back({entry.pipeline.Get(), entry.group.Get(), entry.x, entry.y, entry.indirect.Get(),
                                    entry.indirect_offset});
            }
            bulk_id = lcb_qwen4_t1_bulk_register(device.Get(), transfer.data(), uint32_t(transfer.size()));
            if (bulk_id) {
                bulk_owner = owner;
                bulk_device = device.Get();
            }
        } catch (const std::bad_alloc &) {
            // The preferred replay remains available without the transfer allocation.
        }
    }
#endif

    template <class Check, class Submit>
    bool execute(const void * owner, wgpu::Device & device, wgpu::Queue & queue, const wgpu::Buffer & arena,
                 const Check & check_device, const Submit & submit) {
#ifdef GGML_WEBGPU_QWEN4_T1_BULK
        if (bulk_id && (owner != bulk_owner || device.Get() != bulk_device)) {
            return false;
        }
#else
        (void)owner;
#endif
        size_t next_dispatch = 0;
        size_t next_byte = 0;
        for (const auto & batch : batches) {
            check_device();
            auto encoder = device.CreateCommandEncoder();
            auto pass = encoder.BeginComputePass();
#ifdef GGML_WEBGPU_QWEN4_T1_BULK
            if (bulk_id) {
                const auto count = uint32_t(batch.end_dispatch - next_dispatch);
                if (lcb_qwen4_t1_bulk_encode(bulk_id, pass.Get(), uint32_t(next_dispatch), count)) {
                    next_dispatch = batch.end_dispatch;
                } else {
                    // This encoder may contain a partial batch. Release both
                    // handles before starting over at the same dispatch. No
                    // uniform write or submit has occurred for this batch.
                    pass = nullptr;
                    encoder = nullptr;
                    release_bulk();
                    check_device();
                    encoder = device.CreateCommandEncoder();
                    pass = encoder.BeginComputePass();
                }
            }
#endif
            for (; next_dispatch < batch.end_dispatch; ++next_dispatch) {
                const auto & entry = dispatches[next_dispatch];
                pass.SetPipeline(entry.pipeline);
                pass.SetBindGroup(0, entry.group);
                if (entry.indirect) {
                    pass.DispatchWorkgroupsIndirect(entry.indirect, entry.indirect_offset);
                } else {
                    pass.DispatchWorkgroups(entry.x, entry.y, 1);
                }
            }
            pass.End();
            auto commands = encoder.Finish();
            queue.WriteBuffer(arena, 0, parameters.data() + next_byte, batch.end_uniform - next_byte);
            submit(commands);
            next_byte = batch.end_uniform;
        }
        return true;
    }

  private:
    enum class phase { recording, ready, unsupported };

    struct dispatch {
        wgpu::ComputePipeline pipeline;
        wgpu::BindGroup group;
        uint32_t x;
        uint32_t y;
        wgpu::Buffer indirect;
        uint64_t indirect_offset;
    };

    void retain(dispatch entry) {
        if (!is_recording()) {
            return;
        }
        if (dispatches.size() == max_dispatches) {
            reject();
            return;
        }
        try {
            dispatches.push_back(std::move(entry));
        } catch (const std::bad_alloc &) {
            reject();
        }
    }

    struct batch_end {
        size_t end_dispatch;
        size_t end_uniform;
    };

#ifdef GGML_WEBGPU_QWEN4_T1_BULK
    struct bulk_command {
        WGPUComputePipeline pipeline;
        WGPUBindGroup group;
        uint32_t x;
        uint32_t y;
        WGPUBuffer indirect;
        uint64_t indirect_offset;
    };
    static_assert(sizeof(void *) == 8 && sizeof(bulk_command) == 40 && alignof(bulk_command) == 8 &&
                  offsetof(bulk_command, group) == 8 && offsetof(bulk_command, x) == 16 &&
                  offsetof(bulk_command, y) == 20 && offsetof(bulk_command, indirect) == 24 &&
                  offsetof(bulk_command, indirect_offset) == 32);

    void release_bulk() {
        if (bulk_id) {
            lcb_qwen4_t1_bulk_release(bulk_id);
            bulk_id = 0;
        }
    }

    uint32_t bulk_id = 0;
    const void * bulk_owner = nullptr;
    WGPUDevice bulk_device = nullptr;
    bool bulk_attempted = false;
#endif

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
