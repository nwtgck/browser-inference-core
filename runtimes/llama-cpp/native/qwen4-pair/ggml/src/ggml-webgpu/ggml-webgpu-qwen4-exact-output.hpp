#pragma once

#include <webgpu/webgpu_cpp.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "ggml-webgpu-qwen4-compact.hpp"

namespace qwen4_exact_greedy {

constexpr size_t completion_word_limit = 67;

struct generation {
    const void * context;
    WGPUDevice device;
    uint64_t device_epoch;
    uint64_t output;

    bool operator==(const generation &) const = default;
};

// Owns one output row. All writes follow the producer on the same queue. The
// selector can be discarded independently of the model's mutable state.
class output_row {
  public:
    output_row() = default;
    output_row(const output_row &) = delete;
    output_row & operator=(const output_row &) = delete;

    bool prepare(const void * owner, uint64_t device_epoch, const wgpu::Instance & instance,
                 const wgpu::Device & device, uint32_t vocab_capacity, uint64_t timeout_ns, const char * shader) {
        if (compute_logits || !owner || !device || !device_epoch || !vocab_capacity || vocab_capacity > token_mask) {
            return false;
        }
        wgpu::Limits limits;
        if (device.GetLimits(&limits) != wgpu::Status::Success || !limits.minStorageBufferOffsetAlignment ||
            limits.maxComputeWorkgroupSizeX < width || limits.maxComputeInvocationsPerWorkgroup < width ||
            limits.maxComputeWorkgroupStorageSize < width * 8 || limits.maxStorageBuffersPerShaderStage < 2 ||
            groups_for(vocab_capacity) > limits.maxComputeWorkgroupsPerDimension ||
            uint64_t(vocab_capacity) * 4 > limits.maxBufferSize ||
            uint64_t(vocab_capacity) * 4 + limits.minStorageBufferOffsetAlignment >
                limits.maxStorageBufferBindingSize) {
            return false;
        }
        context = owner;
        epoch = device_epoch;
        wait_timeout = timeout_ns;
        physical = device;
        adapter_instance = instance;
        queue = device.GetQueue();
        capacity = vocab_capacity;
        alignment = limits.minStorageBufferOffsetAlignment;
        snapshot = make_buffer("qwen4 logits snapshot", uint64_t(capacity) * 4,
                               wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::Storage);
        raw_marker = make_buffer("qwen4 raw read marker", 8, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc);
        partials = make_buffer("qwen4 greedy tile winners", groups_for(capacity) * 8, wgpu::BufferUsage::Storage);
        token = make_buffer("qwen4 greedy device token", 8, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
        following_token =
            make_buffer("qwen4 following greedy token", 8,
                        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst);
        token_mailbox =
            make_buffer("qwen4 greedy token mailbox", 4, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead);
        params = make_buffer("qwen4 greedy parameters", 16, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst);
        if (!queue || !snapshot || !raw_marker || !partials || !token || !following_token || !token_mailbox || !params)
            return false;

        wgpu::ShaderSourceWGSL wgsl;
        wgsl.code = shader;
        wgpu::ShaderModuleDescriptor source;
        source.nextInChain = &wgsl;
        const auto module = physical.CreateShaderModule(&source);
        if (!module)
            return false;
        wgpu::ComputePipelineDescriptor pipeline;
        pipeline.compute.module = module;
        pipeline.compute.entryPoint = "stage_one";
        compute_logits = physical.CreateComputePipeline(&pipeline);
        pipeline.compute.entryPoint = "stage_two";
        compute_winner = physical.CreateComputePipeline(&pipeline);
        pipeline.label = "qwen4 following greedy tiles";
        pipeline.compute.entryPoint = "following_one";
        compute_following_logits = physical.CreateComputePipeline(&pipeline);
        pipeline.label = "qwen4 following greedy choice";
        pipeline.compute.entryPoint = "following_two";
        compute_following_winner = physical.CreateComputePipeline(&pipeline);
        return compute_logits && compute_winner && compute_following_logits && compute_following_winner;
    }

    bool select(const generation & version, const wgpu::Buffer & logits, uint64_t offset, uint32_t vocab) {
        return enqueue(version, logits, offset, vocab) && collect(version);
    }

    bool prepare_compact() {
        if (compact)
            return true;
        auto resources = std::make_unique<compact_ranker>();
        if (!resources->prepare(physical, capacity))
            return false;
        compact = std::move(resources);
        return true;
    }

    void discard_compact_resources() {
        compact.reset();
    }

    bool prepare_staged_compact() {
        if (staged_compact)
            return true;
        if (!compact || !compact->prepare_following(physical))
            return false;
        constexpr auto transfer = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
        staged_compact_buffers buffers{
            make_buffer("qwen4 speculative ranked packets", 2 * compact_ranker::packet_bytes,
                        transfer | wgpu::BufferUsage::Storage),
            make_buffer("qwen4 speculative compact completion mailbox", staged_compact_words * sizeof(uint32_t),
                        wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead),
        };
        if (!buffers.packets || !buffers.mailbox)
            return false;
        staged_compact = std::move(buffers);
        return true;
    }

    void discard_staged_compact_resources() {
        staged_compact.reset();
        if (compact)
            compact->discard_following();
    }

    bool select_compact(const generation & version, const wgpu::Buffer & logits, uint64_t offset, uint32_t vocab,
                        ggml_webgpu_qwen4_compact_entry * entries) {
        if (!compact || !entries || !allows(version, logits, offset, vocab))
            return false;
        if (!compact->submit(physical, queue, logits, offset, offset - offset % alignment, snapshot, vocab,
                             version.output))
            return false;
        latest.reset();
        std::array<uint32_t, compact_ranker::packet_words> packet{};
        if (!map_read(compact->staging(), packet.data(), sizeof(packet)) ||
            !validate_compact(packet.data(), version.output, vocab, entries))
            return false;
        latest = version;
        output_bytes = uint64_t(vocab) * sizeof(float);
        selected_token = UINT32_MAX;
        return true;
    }

    bool enqueue(const generation & version, const wgpu::Buffer & logits, uint64_t offset, uint32_t vocab,
                 bool ranked = false, bool retain_snapshot = false) {
        if (!compute_logits || !compute_winner || !allows(version, logits, offset, vocab, retain_snapshot) ||
            (ranked && (!compact || !staged_compact)))
            return false;
        const uint64_t bytes = uint64_t(vocab) * 4;
        const auto base = offset - offset % alignment;
        const auto local = offset - base;
        const uint32_t next_tag = 1 + packet_tag % max_tag;
        const std::array<uint32_t, 4> uniforms{vocab, groups_for(vocab), uint32_t(local / 4), next_tag};
        const auto select_tiles = bind<3>(compute_logits, {{
                                                              entry(0, logits, base, local + bytes),
                                                              entry(1, partials, 0, partials.GetSize()),
                                                              entry(3, params, 0, 16),
                                                          }});
        const auto select_token = bind<3>(compute_winner, {{
                                                              entry(1, partials, 0, partials.GetSize()),
                                                              entry(2, token, 0, 8),
                                                              entry(3, params, 0, 16),
                                                          }});
        if (!select_tiles || !select_token)
            return false;

        auto encoder = physical.CreateCommandEncoder();
        if (!encoder)
            return false;
        if (!retain_snapshot) {
            encoder.CopyBufferToBuffer(logits, offset, snapshot, 0, bytes);
        }
        const auto pass = encoder.BeginComputePass();
        if (!pass)
            return false;
        pass.SetPipeline(compute_logits);
        pass.SetBindGroup(0, select_tiles);
        pass.DispatchWorkgroups(uniforms[1]);
        pass.SetPipeline(compute_winner);
        pass.SetBindGroup(0, select_token);
        pass.DispatchWorkgroups(1);
        pass.End();
        // Setup/dispatch may fail after enqueue. Keep the ordinary fail-open
        // token mailbox available without mapping it on the ranked hot path.
        encoder.CopyBufferToBuffer(token, 4, token_mailbox, 0, 4);

        size_t ranked_slots = 0;
        if (ranked) {
            encoder.ClearBuffer(staged_compact->packets, 0, staged_compact->packets.GetSize());
            ranked_slots = compact->encode(physical, encoder, logits, offset, base, vocab, version.output,
                                           staged_compact->packets, 0, true);
            if (!ranked_slots)
                return false;
        }
        const auto commands = encoder.Finish();
        if (!commands)
            return false;
        // A partially encoded launch cannot expose a previous generation.
        latest.reset();
        queue.WriteBuffer(params, 0, uniforms.data(), sizeof(uniforms));
        if (ranked_slots)
            compact->upload(queue, ranked_slots);
        queue.Submit(1, &commands);
        pending = submission{version, next_tag, vocab, ranked};
        return true;
    }

    bool can_exchange_snapshot(const wgpu::Buffer & candidate, size_t bytes) const {
        constexpr wgpu::BufferUsage usage =
            wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Storage;
        return snapshot && candidate && snapshot.Get() != candidate.Get() && bytes == uint64_t(capacity) * 4 &&
               snapshot.GetSize() == bytes && candidate.GetSize() == bytes && (snapshot.GetUsage() & usage) == usage &&
               (candidate.GetUsage() & usage) == usage;
    }

    void exchange_snapshot(wgpu::Buffer & candidate) noexcept {
        // The guarded staged receipt was collected before publication. Both
        // handles stay live across the exchange, including submitted commands.
        std::swap(snapshot, candidate);
        latest.reset();
    }

    bool resume_snapshot(const generation & next, const wgpu::Buffer & published, bool ranked) {
        return !pending && snapshot.Get() == published.Get() && enqueue(next, snapshot, 0, capacity, ranked, true);
    }

    struct queued_token {
        wgpu::Buffer values;
        uint32_t tag;
        uint32_t vocab;
        bool ranked;
    };

    // Use both words in the next command: the second word authenticates
    // that the token was written by this submission. Access is only valid
    // for a command appended on this queue before the output is collected.
    std::optional<queued_token> after_enqueue(const generation & version) const {
        if (!pending || pending->version != version)
            return std::nullopt;
        return queued_token{token, pending->tag, pending->vocab, pending->ranked};
    }

    struct queued_ranks {
        compact_ranker * ranker;
        wgpu::Buffer packets;
    };

    bool supports_ranked_window() const {
        return compact && staged_compact && !ranked_window_unavailable;
    }

    void disable_ranked_window() {
        ranked_window_unavailable = true;
    }

    std::optional<queued_ranks> after_ranked_enqueue(const generation & version) {
        if (!pending || pending->version != version || !pending->ranked || !supports_ranked_window())
            return std::nullopt;
        return queued_ranks{compact.get(), staged_compact->packets};
    }

    void clear_following() {
        const uint64_t zero = 0;
        queue.WriteBuffer(following_token, 0, &zero, sizeof(zero));
    }

    void encode_following(const generation & version, const wgpu::CommandEncoder & encoder, const wgpu::Buffer & logits,
                          const wgpu::Buffer & admission) {
        if (!pending || pending->version != version || !logits || !admission ||
            logits.GetSize() < uint64_t(pending->vocab) * 4)
            return;
        const auto header = entry(4, admission, 0, 16);
        const auto select_tiles =
            bind<4>(compute_following_logits, {{
                                                  entry(0, logits, 0, uint64_t(pending->vocab) * 4),
                                                  entry(1, partials, 0, partials.GetSize()),
                                                  entry(3, params, 0, 16),
                                                  header,
                                              }});
        const auto select_token = bind<4>(compute_following_winner, {{
                                                                        entry(1, partials, 0, partials.GetSize()),
                                                                        entry(2, following_token, 0, 8),
                                                                        entry(3, params, 0, 16),
                                                                        header,
                                                                    }});
        if (!select_tiles || !select_token)
            return;
        const std::array<uint32_t, 4> uniforms{pending->vocab, groups_for(pending->vocab), 0, pending->tag};
        // The first selector has already been submitted. Reuse the partial
        // storage and uniform after its reads, while its result stays owned.
        queue.WriteBuffer(params, 0, uniforms.data(), sizeof(uniforms));
        const auto pass = encoder.BeginComputePass();
        if (!pass)
            return;
        pass.SetPipeline(compute_following_logits);
        pass.SetBindGroup(0, select_tiles);
        pass.DispatchWorkgroups(uniforms[1]);
        pass.SetPipeline(compute_following_winner);
        pass.SetBindGroup(0, select_token);
        pass.DispatchWorkgroups(1);
        pass.End();
        if (pending->ranked) {
            const auto slots =
                compact->encode(physical, encoder, logits, 0, 0, pending->vocab, following_tag(version.output),
                                staged_compact->packets, compact_ranker::packet_bytes, true, &admission, pending->tag);
            pending->following_ranked = slots != 0;
            if (slots)
                compact->upload(queue, slots);
        }
    }

    bool collect(const generation & version) {
        if (!pending || pending->version != version)
            return false;
        uint32_t packet = 0;
        if (!map_read(token_mailbox, &packet, 4))
            packet = 0;
        return finish(version, packet);
    }

    bool collect_staged(const generation & version, const wgpu::Buffer & header, const wgpu::Buffer & progress,
                        size_t count, const wgpu::Buffer & mailbox, ggml_webgpu_qwen4_staged_selection & result) {
        if (!pending || pending->version != version || count < 3 || count > completion_word_limit)
            return false;
        const auto submission = *pending;
        const auto & destination = submission.ranked ? staged_compact->mailbox : mailbox;
        const auto encoder = physical.CreateCommandEncoder();
        if (!encoder)
            return false;
        encoder.CopyBufferToBuffer(header, 0, destination, 0, 16);
        encoder.CopyBufferToBuffer(progress, 0, destination, 16, count * sizeof(uint32_t));
        const size_t following_offset = (4 + count) * sizeof(uint32_t);
        encoder.ClearBuffer(destination, following_offset, sizeof(uint32_t));
        encoder.CopyBufferToBuffer(following_token, 4, destination, following_offset, sizeof(uint32_t));
        const size_t ranked_offset = following_offset + sizeof(uint32_t);
        if (submission.ranked) {
            encoder.CopyBufferToBuffer(staged_compact->packets, 0, destination, ranked_offset,
                                       2 * compact_ranker::packet_bytes);
        }
        const auto commands = encoder.Finish();
        if (!commands)
            return false;
        if (submission.ranked) {
            // The regular snapshot clears its own mailbox. Clear the distinct
            // ranked header before submission so a dropped copy cannot reuse
            // an older valid receipt after a selector tag wraps.
            const std::array<uint32_t, 4> zero{};
            queue.WriteBuffer(destination, 0, zero.data(), sizeof(zero));
        }
        queue.Submit(1, &commands);
        std::array<uint32_t, staged_compact_words> packet{};
        const size_t bytes = ranked_offset + (submission.ranked ? 2 * compact_ranker::packet_bytes : 0);
        if (!map_read(destination, packet.data(), bytes) || packet[0] != (packet[1] & token_mask) ||
            packet[2] != packet[3] || packet[3] > 1) {
            return false;
        }
        if (packet[1] >> token_bits != pending->tag || packet[0] >= pending->vocab)
            return false;
        const auto following = packet[4 + count];
        const auto following_id = following & token_mask;
        const bool following_valid = following >> token_bits == pending->tag && following_id < pending->vocab;
        if (!finish(version, packet[1]))
            return false;
        const bool ready = packet[3] == 1;
        bool completed = ready;
        for (size_t i = 0; completed && i < count; ++i)
            completed = packet[4 + i] == packet[1];
        result = {packet[0], ready, completed, completed && following_valid ? following_id : UINT32_MAX};
        if (submission.ranked) {
            const auto * first = packet.data() + ranked_offset / sizeof(uint32_t);
            const auto * next = first + compact_ranker::packet_words;
            result.first_compact_count =
                validate_compact(first, version.output, submission.vocab, result.first_compact, result.token);
            if (completed && following_valid && submission.following_ranked) {
                result.next_compact_count = validate_compact(next, following_tag(version.output), submission.vocab,
                                                             result.next_compact, result.next_token);
            }
        }
        return true;
    }

    bool finish(const generation & version, uint32_t packet) {
        if (!pending || pending->version != version)
            return false;
        const auto finished = *pending;
        pending.reset();
        if (packet >> token_bits != finished.tag || (packet & token_mask) >= finished.vocab) {
            // A rejected command buffer can leave the last ID in the mailbox.
            // Disable after the first failed launch, so wrap never mistakes a
            // much earlier result for a newly written packet.
            usable = false;
            return false;
        }
        packet_tag = finished.tag;
        latest = version;
        output_bytes = uint64_t(finished.vocab) * 4;
        selected_token = packet & token_mask;
        return true;
    }

    std::optional<uint32_t> greedy(const generation & version, bool plain_greedy) const {
        if (!plain_greedy || latest != version || selected_token >= capacity)
            return std::nullopt;
        return selected_token;
    }

    // Borrowed result slot. The first word is the I32 token. A same-queue
    // consumer is submitted before the next select can reuse it.
    const wgpu::Buffer * device_token(const generation & version) const {
        return latest == version && selected_token < capacity ? &token : nullptr;
    }

    bool completed(const generation & version) const {
        return latest == version;
    }

    bool read_raw(const generation & version, void * destination, size_t bytes, wgpu::Buffer staging = nullptr) {
        if (latest != version || !destination || bytes != output_bytes)
            return false;
        const size_t marker_offset = (bytes + 7) & ~size_t(7);
        const size_t transfer_bytes = marker_offset + sizeof(uint64_t);
        if (!staging || staging.GetSize() < transfer_bytes) {
            staging = make_buffer("qwen4 lazy logits mailbox", transfer_bytes,
                                  wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead);
        }
        if (!staging || raw_read_sequence == UINT64_MAX)
            return false;
        auto encoder = physical.CreateCommandEncoder();
        if (!encoder)
            return false;
        encoder.CopyBufferToBuffer(snapshot, 0, staging, 0, bytes);
        encoder.CopyBufferToBuffer(raw_marker, 0, staging, marker_offset, sizeof(uint64_t));
        const auto commands = encoder.Finish();
        if (!commands)
            return false;
        const uint64_t stamp = ++raw_read_sequence;
        queue.WriteBuffer(raw_marker, 0, &stamp, sizeof(stamp));
        queue.Submit(1, &commands);
        return with_mapped_range(staging, transfer_bytes, [&] {
            uint64_t actual = 0;
            return staging.ReadMappedRange(marker_offset, &actual, sizeof(actual)) == wgpu::Status::Success &&
                   actual == stamp && staging.ReadMappedRange(0, destination, bytes) == wgpu::Status::Success;
        });
    }

  private:
    static size_t validate_compact(const uint32_t * packet, uint64_t tag, uint32_t vocab,
                                   ggml_webgpu_qwen4_compact_entry * entries, uint32_t top = UINT32_MAX) {
        const auto count = uint32_t(std::min<size_t>(vocab, compact_ranker::count_limit));
        if (packet[0] != uint32_t(tag) || packet[1] != uint32_t(tag >> 32) || packet[2] != count || packet[3] != 1 ||
            (top != UINT32_MAX && packet[4] != top))
            return 0;

        auto previous = UINT32_MAX;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t id = packet[4 + i * 2];
            const uint32_t bits = packet[5 + i * 2];
            const uint32_t magnitude = bits & 0x7fffffffu;
            const uint32_t ordered =
                magnitude == 0 ? 0x80000000u : bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
            if (id >= vocab || magnitude >= 0x7f800000u || ordered >= previous)
                return 0;
            previous = ordered;
        }
        for (uint32_t i = 0; i < count; ++i) {
            entries[i] = {packet[4 + i * 2], packet[5 + i * 2]};
        }
        return count;
    }

    static constexpr size_t staged_compact_words = 5 + completion_word_limit + 2 * compact_ranker::packet_words;
    static constexpr uint64_t following_tag(uint64_t version) {
        return version ^ (uint64_t(1) << 63);
    }

    struct staged_compact_buffers {
        wgpu::Buffer packets;
        wgpu::Buffer mailbox;
    };

    bool allows(const generation & version, const wgpu::Buffer & logits, uint64_t offset, uint32_t vocab,
                bool retain_snapshot = false) const {
        if (pending || !usable || !logits || version.context != context || version.device != physical.Get() ||
            version.device_epoch != epoch || !version.output || (latest && version.output <= latest->output) ||
            !vocab || vocab > capacity || offset % 4 ||
            (retain_snapshot ? (logits.Get() != snapshot.Get() || offset != 0) : logits.Get() == snapshot.Get()))
            return false;
        constexpr wgpu::BufferUsage usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::Storage;
        const auto size = logits.GetSize();
        return (logits.GetUsage() & usage) == usage && offset <= size && uint64_t(vocab) * 4 <= size - offset;
    }

    struct submission {
        generation version;
        uint32_t tag;
        uint32_t vocab;
        bool ranked = false;
        bool following_ranked = false;
    };

    static constexpr uint32_t width = 128;
    static constexpr uint32_t tile = width * 8;
    static constexpr uint32_t token_bits = 18;
    static constexpr uint32_t token_mask = (1u << token_bits) - 1;
    static constexpr uint32_t max_tag = (1u << (32 - token_bits)) - 1;

    static constexpr uint32_t groups_for(uint32_t vocab) {
        return 1 + (vocab - 1) / tile;
    }

    wgpu::Buffer make_buffer(const char * label, uint64_t bytes, wgpu::BufferUsage usage) const {
        wgpu::BufferDescriptor descriptor;
        descriptor.label = label;
        descriptor.size = bytes;
        descriptor.usage = usage;
        return physical.CreateBuffer(&descriptor);
    }

    static wgpu::BindGroupEntry entry(uint32_t binding, const wgpu::Buffer & buffer, uint64_t offset, uint64_t size) {
        wgpu::BindGroupEntry result;
        result.binding = binding;
        result.buffer = buffer;
        result.offset = offset;
        result.size = size;
        return result;
    }

    template <size_t Size>
    wgpu::BindGroup bind(const wgpu::ComputePipeline & pipeline,
                         const std::array<wgpu::BindGroupEntry, Size> & entries) const {
        wgpu::BindGroupDescriptor descriptor;
        descriptor.layout = pipeline.GetBindGroupLayout(0);
        descriptor.entryCount = entries.size();
        descriptor.entries = entries.data();
        return physical.CreateBindGroup(&descriptor);
    }

    template <typename Read> bool with_mapped_range(const wgpu::Buffer & staging, size_t bytes, Read read_data) const {
        auto status = std::make_shared<wgpu::MapAsyncStatus>(wgpu::MapAsyncStatus::Error);
        const auto read = staging.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::AllowSpontaneous,
                                           [status](wgpu::MapAsyncStatus value, wgpu::StringView) { *status = value; });
        if (adapter_instance.WaitAny(read, wait_timeout) != wgpu::WaitStatus::Success) {
            staging.Unmap();
            return false;
        }
        if (*status != wgpu::MapAsyncStatus::Success)
            return false;
        const bool ok = read_data();
        staging.Unmap();
        return ok;
    }

    bool map_read(const wgpu::Buffer & staging, void * destination, size_t bytes) const {
        return with_mapped_range(
            staging, bytes, [&] { return staging.ReadMappedRange(0, destination, bytes) == wgpu::Status::Success; });
    }

    const void * context = nullptr;
    uint64_t epoch = 0;
    uint64_t wait_timeout = 0;
    uint32_t capacity = 0;
    uint32_t alignment = 0;
    wgpu::Instance adapter_instance;
    wgpu::Device physical;
    wgpu::Queue queue;
    wgpu::Buffer snapshot, raw_marker, partials, token, following_token, token_mailbox, params;
    wgpu::ComputePipeline compute_logits, compute_winner, compute_following_logits, compute_following_winner;
    std::unique_ptr<compact_ranker> compact;
    std::optional<staged_compact_buffers> staged_compact;
    bool ranked_window_unavailable = false;
    std::optional<submission> pending;
    std::optional<generation> latest;
    uint64_t output_bytes = 0;
    uint64_t raw_read_sequence = 0;
    uint32_t selected_token = 0;
    uint32_t packet_tag = 0;
    bool usable = true;
};

} // namespace qwen4_exact_greedy
