#pragma once

#include "ggml-webgpu-qwen4-window-contract.hpp"
#include "ggml-webgpu-qwen4-shaders.h"

#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
#include "ggml-webgpu-qwen4-window-profile.hpp"
#endif
#include <guarded-plan.hpp>

#include <atomic>
#include <bit>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>

namespace qwen4_provider_window {

struct region {
    wgpu::Buffer buffer;
    uint64_t offset = 0, bytes = 0;
};

inline constexpr unsigned max_ple_shards = 6;

struct directory_binding {
    wgpu::ComputePipeline pipeline;
    region keys, values;
    std::span<const wgpu::Buffer> ple_shards{};
    bool resident_embedding = false;

    bool aliases(const wgpu::Buffer & buffer) const {
        if (buffer.Get() == keys.buffer.Get() || buffer.Get() == values.buffer.Get())
            return true;
        for (const auto & shard : ple_shards) {
            if (buffer.Get() == shard.Get())
                return true;
        }
        return false;
    }
};

struct directory_entries {
    std::array<wgpu::BindGroupEntry, 7 + max_ple_shards> entries{};
    size_t count = 0;

    void append(unsigned slot, const region & range) {
        auto & entry = entries[count++];
        entry.binding = slot;
        entry.buffer = range.buffer;
        entry.offset = range.offset;
        entry.size = range.bytes;
    }
};

inline directory_entries row_directory_entries(const directory_binding & directory, const region & selector,
                                               const region & activation, const region & params, const region & receipt,
                                               const region & progress) {
    directory_entries entries;
    entries.append(0, selector);
    if (!directory.resident_embedding) {
        entries.append(1, directory.keys);
        entries.append(2, directory.values);
    }
    entries.append(3, activation);
    entries.append(4, params);
    entries.append(5, receipt);
    entries.append(6, progress);
    for (size_t i = 0; i < directory.ple_shards.size(); ++i) {
        const auto & shard = directory.ple_shards[i];
        entries.append(7 + i, {shard, 0, shard.GetSize()});
    }
    return entries;
}

struct phase_binding {
    region activation, logits;
    uint32_t logit_word;
    std::array<uint32_t, 52> lookup_params;
};

// The enclosing provider serializes calls and owns the arena and its undo
// ranges. This object holds bindings strongly, keeps the base selector alive,
// and can't be rearmed until the caller has retired the physical transaction.
class queue_window {
    enum class capture_status { unattempted, unavailable, ready };

  public:
    enum class submission { rejected, pending, needs_retirement };
    using ranker_type = qwen4_exact_greedy::compact_ranker;
    static_assert(ranks_per_row == ranker_type::count_limit && sizeof(compact_rank_wire) == ranker_type::packet_bytes);

    struct ranked_resources {
        wgpu::Buffer seed, packets, mailbox;
        std::array<wgpu::Buffer, max_steps + 1> configs;
        ranked_wire received;
    };

    struct retention_resources {
        struct scratch {
            wgpu::Buffer params, grid, progress;
        };
        std::array<scratch, max_steps> attempts;
        wgpu::ComputePipeline build, copy, finish;
        wgpu::Buffer stamp;
    };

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

    // A recycled window keeps this decision for the life of its device lease.
    // Rejected optional resources must not cause another checked wait on each window.
    bool begin_capture_setup() {
        if (capture_state != capture_status::unattempted)
            return false;
        capture_state = capture_status::unavailable;
        return true;
    }

    std::unique_ptr<retention_resources> make_retention() const {
        auto out = std::make_unique<retention_resources>();
        const auto module = shader(wgsl_qwen4_window_retention);
        if (!module)
            return {};
        out->build = pipeline(module, "schedule_capture");
        out->copy = pipeline(module, "copy_logits");
        out->finish = pipeline(module, "finish_capture");
        constexpr auto storage = wgpu::BufferUsage::Storage;
        constexpr auto dst = wgpu::BufferUsage::CopyDst;
        out->stamp =
            allocate(sizeof(retained_row_wire), storage | dst | wgpu::BufferUsage::CopySrc, "qwen4 capture receipt");
        if (!out->build || !out->copy || !out->finish || !out->stamp)
            return {};
        for (auto & attempt : out->attempts) {
            attempt.params =
                allocate(18 * sizeof(uint32_t), wgpu::BufferUsage::Uniform | dst, "qwen4 capture parameters");
            attempt.grid = allocate(12, storage | dst | wgpu::BufferUsage::Indirect, "qwen4 capture grid");
            attempt.progress = allocate(4, storage | dst, "qwen4 capture progress");
            if (!attempt.params || !attempt.grid || !attempt.progress)
                return {};
        }
        return out;
    }

    void attach_retention(std::unique_ptr<retention_resources> prepared) {
        retention = std::move(prepared);
        if (retention)
            capture_state = capture_status::ready;
    }

    bool begin_ranked_setup() {
        if (ranked_attempted)
            return false;
        ranked_attempted = true;
        return true;
    }

    std::unique_ptr<ranked_resources> make_ranked() const {
        constexpr auto transfer = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
        auto out = std::make_unique<ranked_resources>();
        out->seed = allocate(8, transfer | wgpu::BufferUsage::Storage, "qwen4 ranked window proposed seed");
        out->packets = allocate(max_steps * sizeof(compact_rank_wire), transfer, "qwen4 ranked window packets");
        out->mailbox = allocate(sizeof(ranked_wire), wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead,
                                "qwen4 ranked window terminal mailbox");
        if (!out->seed || !out->packets || !out->mailbox)
            return {};
        for (auto & config : out->configs) {
            config = allocate(32, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform,
                              "qwen4 ranked proposal parameters");
            if (!config)
                return {};
        }
        return out;
    }

    void attach_ranked(std::unique_ptr<ranked_resources> prepared) {
        ranked = std::move(prepared);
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
                      std::span<const phase_binding> bindings, Snapshot snapshot, Dispatch dispatch, Healthy healthy,
                      const wgpu::Buffer & isolated, ranker_type * ranker, const wgpu::Buffer & base_packet) {
        if (!initialized || pending || !healthy() || !admissible(request) || request.key.queue != queue.Get() ||
            request.key.transaction <= last_transaction || request.vocabulary > vocabulary_capacity ||
            bindings.size() != request.count || seed.bytes != 8 || !valid(seed, wgpu::BufferUsage::CopySrc))
            return submission::rejected;
        const bool use_rank = request.ranking.has_value();
        if (use_rank && (!ranker || !ranked || !base_packet || base_packet.GetSize() < sizeof(compact_rank_wire)))
            return submission::rejected;
        const region proposal_seed = use_rank ? region{ranked->seed, 0, 8} : seed;
        const auto & terminal_buffer = use_rank ? ranked->mailbox : mailbox;
        if (request.count) {
            if (!directory.pipeline || directory.ple_shards.size() > max_ple_shards ||
                (directory.resident_embedding
                     ? directory.ple_shards.empty() || directory.keys.buffer || directory.values.buffer
                     : !valid(directory.keys) || !valid(directory.values) ||
                           directory.keys.buffer.Get() == directory.values.buffer.Get()))
                return submission::rejected;
            for (const auto & shard : directory.ple_shards) {
                if (!shard || !valid({shard, 0, shard.GetSize()}))
                    return submission::rejected;
            }
        }

        std::array<stage_groups, max_steps> resources;
        for (unsigned i = 0; i < request.count; ++i) {
            const auto & binding = bindings[i];
            if (!valid(binding.activation) || !valid(binding.logits) ||
                uint64_t(binding.logit_word) + request.vocabulary > binding.logits.bytes / 4 ||
                directory.aliases(binding.activation.buffer))
                return submission::rejected;
            const auto & params = binding.lookup_params;
            if (params[0] != request.phases[i].tag || params[1] != request.vocabulary ||
                params[2] != request.key.model_generation || params[3] != request.key.cache_generation ||
                params[10] != 1)
                return submission::rejected;
            resources[i] = bind_stage(steps[i], proposal_seed, directory, binding);
            if (!resources[i])
                return submission::rejected;
        }

        std::array<capture_groups, max_steps> capture;
        bool capturing = request.count && capture_state == capture_status::ready &&
                         valid({isolated, 0, uint64_t(request.vocabulary) * sizeof(float)});
        for (unsigned i = 0; capturing && i < request.count; ++i) {
            const unsigned next = i + 1 < request.count ? i + 1 : i;
            capturing = isolated.Get() != bindings[i].logits.buffer.Get() &&
                        isolated.Get() != bindings[i].activation.buffer.Get();
            if (capturing) {
                capture[i] = bind_capture(i, next, request.vocabulary, bindings[i].logits, isolated);
                capturing = bool(capture[i]);
            }
        }

        const auto finish_phase = [&](const auto & encode, unsigned capture_index) -> wgpu::CommandBuffer {
            auto encoder = device.CreateCommandEncoder();
            if (!encoder || !encode(encoder))
                return {};
            if (!capturing || capture_index >= request.count)
                return encoder.Finish();
            if (encode_capture(encoder, capture_index, capture[capture_index])) {
                auto with_capture = encoder.Finish();
                if (with_capture)
                    return with_capture;
            }
            // This encoder was never submitted. Rebuild the required passes
            // and leave the capture field in the terminal mailbox zero.
            capturing = false;
            capture_state = capture_status::unavailable;
            encoder = nullptr;
            if (!healthy())
                return {};
            encoder = device.CreateCommandEncoder();
            return encoder && encode(encoder) ? encoder.Finish() : wgpu::CommandBuffer{};
        };

        auto initial = device.CreateCommandEncoder();
        if (!initial)
            return submission::rejected;
        initial.ClearBuffer(terminal_buffer);
        initial.ClearBuffer(receipts, 0, receipts.GetSize());
        if (use_rank) {
            initial.ClearBuffer(ranked->seed);
            initial.ClearBuffer(ranked->packets);
            if (!ranker->encode_proposal(device, initial, base_packet, {ranked->configs[0], ranked->seed}))
                return submission::rejected;
        }
        if (capturing) {
            initial.ClearBuffer(retention->stamp, 0, retention->stamp.GetSize());
            for (unsigned i = 0; i < request.count; ++i) {
                const auto & attempt = retention->attempts[i];
                initial.ClearBuffer(attempt.grid, 0, 12);
                initial.ClearBuffer(attempt.progress, 0, 4);
            }
        }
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
        if (use_rank) {
            write_proposal(request, 0, request.ranking->seed_generation, request.seed_tag);
            for (unsigned i = 0; i < request.count; ++i)
                write_proposal(request, i + 1, request.phases[i].graph_generation, request.phases[i].tag);
        }
        backup_ordered = request.count != 0;
        queue.Submit(1, &checkpoint_command);
        bool ranking_available = use_rank;
        for (unsigned i = 0; i < request.count; ++i) {
            const auto & step = steps[i];
            const auto & resource = resources[i];
            const auto inputs = parameters(request, i);
            const auto & lookup_params = bindings[i].lookup_params;
            const auto tile_count = groups(request.vocabulary);
            const std::array<uint32_t, 4> argmax{request.vocabulary, tile_count, bindings[i].logit_word,
                                                 request.phases[i].tag};

            // The successor's frozen input uploads happen in dispatch(), after
            // this submit, and can alias the preceding stage's arena logits.
            const auto admission = finish_phase(
                [&](const wgpu::CommandEncoder & encoder) {
                    return dispatch_pass(encoder, advance, resource.advance) &&
                           dispatch_pass(encoder, directory.pipeline, resource.lookup) &&
                           dispatch_pass(encoder, qualify, resource.qualify);
                },
                i ? i - 1 : request.count);
            if (!admission || !healthy())
                return submission::needs_retirement;
            queue.WriteBuffer(step.params, 0, inputs.data(), sizeof(inputs));
            queue.WriteBuffer(step.lookup_params, 0, lookup_params.data(), sizeof(lookup_params));
            if (capturing) {
                const auto & key = request.key;
                const auto & phase = request.phases[i];
                const std::array<uint32_t, 18> params{
                    uint32_t(key.transaction),
                    uint32_t(key.transaction >> 32),
                    uint32_t(key.device_epoch),
                    uint32_t(key.device_epoch >> 32),
                    uint32_t(key.prefix_revision),
                    uint32_t(key.prefix_revision >> 32),
                    uint32_t(phase.graph_generation),
                    uint32_t(phase.graph_generation >> 32),
                    key.model_generation,
                    key.cache_generation,
                    i,
                    phase.position,
                    phase.tag,
                    phase.batches,
                    request.vocabulary,
                    bindings[i].logit_word,
                    uint32_t(i + 1 < request.count),
                    0,
                };
                queue.WriteBuffer(retention->attempts[i].params, 0, params.data(), sizeof(params));
            }
            queue.Submit(1, &admission);
            if (dispatch(i, request.phases[i], gate_for(i)) != request.phases[i].batches || !healthy())
                return submission::needs_retirement;

            size_t rank_slots = 0;
            auto completed = finish_phase(
                [&](const wgpu::CommandEncoder & encoder) {
                    if (use_rank) {
                        if (!ranking_available)
                            return true;
                        const auto & row = bindings[i].logits;
                        const ranker_type::proposal proposal{ranked->configs[i + 1], step.winner};
                        rank_slots = ranker->encode(
                            device, encoder, row.buffer, row.offset + 4ull * bindings[i].logit_word, row.offset,
                            request.vocabulary, request.phases[i].graph_generation, ranked->packets,
                            i * sizeof(compact_rank_wire), true, &step.gate, request.phases[i].tag, &proposal);
                        return rank_slots && dispatch_pass(encoder, certify, resource.certify);
                    }
                    return dispatch_pass(encoder, tiles, resource.tiles, tile_count) &&
                           dispatch_pass(encoder, choose, resource.choose) &&
                           dispatch_pass(encoder, certify, resource.certify);
                },
                i + 1 == request.count && (!use_rank || ranking_available) ? i : request.count);
            if (!completed && use_rank && ranking_available && healthy()) {
                // No ranked encoder was submitted. Leave the phase unproved
                // so later graphs are gated off and the owner restores the base.
                ranking_available = false;
                capturing = false;
                completed = finish_phase([](const wgpu::CommandEncoder &) { return true; }, request.count);
            }
            if (!completed || !healthy())
                return submission::needs_retirement;
            if (!use_rank)
                queue.WriteBuffer(step.greedy_params, 0, argmax.data(), sizeof(argmax));
            else if (ranking_available)
                ranker->upload(queue, rank_slots);
            queue.Submit(1, &completed);
        }

        const auto terminal = device.CreateCommandEncoder();
        if (!terminal)
            return submission::needs_retirement;
        terminal.CopyBufferToBuffer(proposal_seed.buffer, proposal_seed.offset, terminal_buffer, offsetof(wire, seed),
                                    8);
        terminal.CopyBufferToBuffer(receipts, 0, terminal_buffer, offsetof(wire, steps), receipts.GetSize());
        terminal.CopyBufferToBuffer(marker, 0, terminal_buffer, offsetof(wire, terminal_transaction), 8);
        if (request.count) {
            terminal.CopyBufferToBuffer(checkpoint, 0, terminal_buffer, offsetof(wire, checkpoint_transaction), 8);
        }
        if (use_rank) {
            terminal.CopyBufferToBuffer(seed.buffer, seed.offset, terminal_buffer, offsetof(ranked_wire, original_seed),
                                        8);
            terminal.CopyBufferToBuffer(base_packet, 0, terminal_buffer, offsetof(ranked_wire, rows),
                                        sizeof(compact_rank_wire));
            terminal.CopyBufferToBuffer(ranked->packets, 0, terminal_buffer,
                                        offsetof(ranked_wire, rows) + sizeof(compact_rank_wire),
                                        ranked->packets.GetSize());
        }
        if (capturing) {
            terminal.CopyBufferToBuffer(retention->stamp, 0, terminal_buffer, offsetof(wire, captured),
                                        sizeof(retained_row_wire));
            // Keep the existing raw readback's independently checked transaction marker.
            terminal.CopyBufferToBuffer(retention->stamp, 2 * sizeof(uint32_t), captured, 0, sizeof(uint64_t));
        }
        const auto copy = terminal.Finish();
        if (!copy || !healthy())
            return submission::needs_retirement;
        queue.Submit(1, &copy);
        awaiting_map = true;
        return submission::pending;
    }

    template <class Healthy>
    result collect(
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::provider & profile,
#endif
        const identity & current, const wgpu::Instance & instance, uint64_t timeout, Healthy healthy) {
        if (!pending || !awaiting_map || pending->key != current || !healthy())
            return {};
        awaiting_map = false;
        const bool use_rank = pending->ranking.has_value();
        const auto & result_buffer = use_rank ? ranked->mailbox : mailbox;
        const size_t result_bytes = use_rank ? sizeof(ranked_wire) : sizeof(wire);
        auto mapped = std::make_shared<std::atomic<bool>>(false);
        const auto future =
            result_buffer.MapAsync(wgpu::MapMode::Read, 0, result_bytes, wgpu::CallbackMode::AllowSpontaneous,
                                   [mapped](wgpu::MapAsyncStatus status, wgpu::StringView) {
                                       mapped->store(status == wgpu::MapAsyncStatus::Success);
                                   });
#if defined(LCB_WEBGPU_PRODUCTION_PROFILE)
        qwen4_window_profile::phase map_wait(profile, profile.map_wait_us);
        const auto waited = instance.WaitAny(future, timeout);
        map_wait.finish();
        if (waited != wgpu::WaitStatus::Success) {
#else
        if (instance.WaitAny(future, timeout) != wgpu::WaitStatus::Success) {
#endif
            result_buffer.Unmap();
            return {};
        }
        if (!mapped->load())
            return {};
        wire observed{};
        void * destination = use_rank ? static_cast<void *>(&ranked->received) : &observed;
        const auto read = result_buffer.ReadMappedRange(0, destination, result_bytes);
        result_buffer.Unmap();
        if (read != wgpu::Status::Success || !healthy())
            return {};
        auto certified =
            use_rank ? verify_ranked(*pending, current, ranked->received) : verify(*pending, current, observed);
        backup_confirmed = certified.checkpoint;
        const auto & captured_row = use_rank ? ranked->received.train.captured : observed.captured;
        if (certified.prefix &&
            retains_offered_row(*pending, current, certified, captured_row, certified.prefix->completed))
            certified.captured = certified.prefix->completed;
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
    void write_proposal(const plan & request, unsigned ordinal, uint64_t generation, uint32_t stamp_tag) const {
        // The last rank has no successor. Its stamped argmax is only used
        // for structural checks and never replaces the last stock sample.
        const bool proposes_input = ordinal < request.count;
        const auto & parameters = *request.ranking;
        const std::array<uint32_t, 8> data{
            uint32_t(generation),
            uint32_t(generation >> 32),
            request.vocabulary,
            stamp_tag,
            std::bit_cast<uint32_t>(proposes_input ? parameters.draws[ordinal] : 0.0f),
            std::bit_cast<uint32_t>(proposes_input ? parameters.top_p : 0.0f),
            std::bit_cast<uint32_t>(proposes_input ? parameters.temperature : 1.0f),
            0,
        };
        queue.WriteBuffer(ranked->configs[ordinal], 0, data.data(), sizeof(data));
    }

    struct stage_buffers {
        wgpu::Buffer params, lookup_params, selector, backup, lookup, gate, progress, greedy_params, winner;
    };
    struct stage_groups {
        wgpu::BindGroup advance, lookup, qualify, tiles, choose, certify;
        explicit operator bool() const {
            return advance && lookup && qualify && tiles && choose && certify;
        }
    };

    struct capture_groups {
        wgpu::BindGroup build, copy, finish;
        explicit operator bool() const {
            return build && copy && finish;
        }
    };

    capture_groups bind_capture(unsigned i, unsigned successor, uint32_t vocab, const region & source,
                                const wgpu::Buffer & isolated) const {
        const auto & attempt = retention->attempts[i];
        return {
            bind(retention->build,
                 {entry(0, attempt.params), entry(1, receipts), entry(2, steps[successor].gate), entry(3, attempt.grid),
                  entry(4, attempt.progress), entry(5, retention->stamp), entry(8, steps[successor].lookup)}),
            bind(retention->copy, {entry(0, attempt.params), entry(4, attempt.progress), entry(6, source),
                                   entry(7, {isolated, 0, uint64_t(vocab) * sizeof(float)})}),
            bind(retention->finish, {entry(0, attempt.params), entry(1, receipts), entry(3, attempt.grid),
                                     entry(4, attempt.progress), entry(5, retention->stamp)}),
        };
    }

    bool encode_capture(const wgpu::CommandEncoder & encoder, unsigned i, const capture_groups & groups) const {
        if (!dispatch_pass(encoder, retention->build, groups.build))
            return false;
        const auto pass = encoder.BeginComputePass();
        if (!pass)
            return false;
        pass.SetPipeline(retention->copy);
        pass.SetBindGroup(0, groups.copy);
        pass.DispatchWorkgroupsIndirect(retention->attempts[i].grid, 0);
        pass.End();
        return dispatch_pass(encoder, retention->finish, groups.finish);
    }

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

    wgpu::BindGroup bind_entries(const wgpu::ComputePipeline & pipeline,
                                 std::span<const wgpu::BindGroupEntry> entries) const {
        wgpu::BindGroupDescriptor desc{};
        desc.layout = pipeline.GetBindGroupLayout(0);
        desc.entryCount = entries.size();
        desc.entries = entries.data();
        return device.CreateBindGroup(&desc);
    }

    wgpu::BindGroup bind(const wgpu::ComputePipeline & pipeline,
                         std::initializer_list<wgpu::BindGroupEntry> entries) const {
        return bind_entries(pipeline, {entries.begin(), entries.size()});
    }

    wgpu::BindGroup bind_directory(const stage_buffers & step, const directory_binding & directory,
                                   const region & activation) const {
        const auto entries =
            row_directory_entries(directory, {step.selector, 0, step.selector.GetSize()}, activation,
                                  {step.lookup_params, 0, step.lookup_params.GetSize()},
                                  {step.lookup, 0, step.lookup.GetSize()}, {step.backup, 0, step.backup.GetSize()});
        return bind_entries(directory.pipeline, {entries.entries.data(), entries.count});
    }

    stage_groups bind_stage(const stage_buffers & step, const region & base, const directory_binding & directory,
                            const phase_binding & binding) const {
        return {
            bind(advance, {entry(0, step.params), entry(1, base), entry(2, receipts), entry(3, checkpoint),
                           entry(4, step.lookup_params), entry(5, step.selector), entry(6, step.backup)}),
            directory.ple_shards.empty()
                ? bind(directory.pipeline, {entry(0, step.selector), entry(1, directory.keys),
                                            entry(2, directory.values), entry(3, binding.activation),
                                            entry(4, step.lookup_params), entry(5, step.lookup), entry(6, step.backup)})
                : bind_directory(step, directory, binding.activation),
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
    std::unique_ptr<retention_resources> retention;
    capture_status capture_state = capture_status::unattempted;
    std::unique_ptr<ranked_resources> ranked;
    bool ranked_attempted = false;
};

} // namespace qwen4_provider_window
