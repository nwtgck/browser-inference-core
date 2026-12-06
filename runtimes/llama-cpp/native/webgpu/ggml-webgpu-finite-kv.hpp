#pragma once

#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace webgpu_finite_kv {

struct span {
    uint64_t offset;
    uint64_t size;

    uint64_t end() const {
        return offset + size;
    }
    bool operator==(const span &) const = default;
};

struct pair_spec {
    span key;
    span value;
    uint32_t rows;
};

struct proof {
    wgpu::Buffer flags;
    uint32_t word;
};

struct checkpoint_copy {
    WGPUBuffer backing = nullptr;
    proof state{};
    uint64_t generation = 0;
    uint64_t undo_offset = 0;
};

struct writer {
    proof state;
    WGPUBuffer backing;
    span destination;
    uint32_t rows;
    uint32_t bit;
};

struct permission {
    WGPUComputePipeline pipeline;
    std::span<const wgpu::BindGroupEntry> readonly_entries;
    const writer * destination = nullptr;
    uint32_t destination_binding = 0;
};

class registry {
    struct interval {
        span range;
        uint32_t word;
        uint32_t bit;
    };
    struct pair_state {
        pair_spec spec;
        bool unknown = false;
    };
    struct owner {
        wgpu::Buffer flags;
        uint64_t bytes;
        uint64_t generation;
        std::vector<pair_state> pairs;
        std::vector<interval> intervals;
        size_t remaining;
    };

    mutable std::mutex mutex;
    std::unordered_map<WGPUBuffer, owner> owners;
    std::atomic<size_t> active{0};

    static auto first_overlap(const owner & storage, uint64_t offset) {
        return std::lower_bound(storage.intervals.begin(), storage.intervals.end(), offset,
                                [](const interval & entry, uint64_t pos) { return entry.range.end() <= pos; });
    }

    void poison(wgpu::Queue & queue, owner & storage, uint32_t word) {
        auto & pair = storage.pairs[word];
        if (!pair.unknown) {
            constexpr uint32_t both_unknown = 3;
            queue.WriteBuffer(storage.flags, sizeof(uint32_t) * uint64_t(word), &both_unknown, sizeof(both_unknown));
            // Publish the host state only after enqueueing the sticky GPU poison.
            pair.unknown = true;
            if (--storage.remaining == 0) {
                active.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    static bool contains(const owner & storage, span target) {
        return target.offset <= storage.bytes && target.size <= storage.bytes - target.offset;
    }

    void invalidate_locked(wgpu::Queue & queue, owner & storage, span target) {
        if (!contains(storage, target)) {
            for (uint32_t word = 0; word < storage.pairs.size(); ++word) {
                poison(queue, storage, word);
            }
            return;
        }
        for (auto entry = first_overlap(storage, target.offset);
             entry != storage.intervals.end() && entry->range.offset < target.end(); ++entry) {
            poison(queue, storage, entry->word);
        }
    }

    static bool is_readonly(const wgpu::BindGroupEntry & entry, const permission & access) {
        return std::any_of(access.readonly_entries.begin(), access.readonly_entries.end(),
                           [&](const wgpu::BindGroupEntry & read) {
                               return read.binding == entry.binding && read.buffer.Get() == entry.buffer.Get() &&
                                      read.offset == entry.offset && read.size == entry.size;
                           });
    }

    // Match exactly the bindings for which immediate encoding would require
    // invalidation. The callback selects whether to apply or just test it.
    template <typename Owners, typename Check>
    static bool check_untracked(Owners & owners, WGPUComputePipeline pipeline,
                                std::span<const wgpu::BindGroupEntry> entries, const permission * access,
                                const Check & check) {
        const bool authorized_pipeline = access && access->pipeline == pipeline;
        for (const auto & entry : entries) {
            if (!entry.size || (authorized_pipeline && is_readonly(entry, *access))) {
                continue;
            }
            const auto found = owners.find(entry.buffer.Get());
            if (found == owners.end()) {
                continue;
            }
            auto & storage = found->second;
            const span target{entry.offset, entry.size};
            const auto * write = authorized_pipeline ? access->destination : nullptr;
            if (write && entry.binding == access->destination_binding && write->backing == entry.buffer.Get() &&
                write->destination == target && write->state.flags.Get() == storage.flags.Get() &&
                write->state.word < storage.pairs.size() && !storage.pairs[write->state.word].unknown) {
                continue;
            }
            if (!check(storage, target)) {
                return false;
            }
        }
        return true;
    }

  public:
    bool empty() const {
        return active.load(std::memory_order_acquire) == 0;
    }

    bool register_fresh(WGPUBuffer backing, uint64_t bytes, uint64_t generation, std::span<const pair_spec> pairs,
                        const wgpu::Buffer & flags) {
        if (!backing || !flags || pairs.empty() || pairs.size() > UINT32_MAX ||
            flags.GetSize() != uint64_t(pairs.size()) * sizeof(uint32_t)) {
            return false;
        }
        owner candidate{flags, bytes, generation, {}, {}, pairs.size()};
        for (uint32_t word = 0; word < pairs.size(); ++word) {
            const auto & pair = pairs[word];
            if (pair.rows < 16384 || pair.rows > 32768 || pair.key.size != uint64_t(pair.rows) * 1024 ||
                pair.value.size != pair.key.size || pair.key.offset > bytes || pair.value.offset > bytes ||
                pair.key.size > bytes - pair.key.offset || pair.value.size > bytes - pair.value.offset) {
                return false;
            }
            candidate.pairs.push_back({pair});
            candidate.intervals.push_back({pair.key, word, 1});
            candidate.intervals.push_back({pair.value, word, 2});
        }
        std::sort(candidate.intervals.begin(), candidate.intervals.end(),
                  [](const interval & left, const interval & right) { return left.range.offset < right.range.offset; });
        for (size_t i = 1; i < candidate.intervals.size(); ++i) {
            if (candidate.intervals[i - 1].range.end() > candidate.intervals[i].range.offset) {
                return false;
            }
        }
        std::lock_guard lock(mutex);
        if (!owners.emplace(backing, std::move(candidate)).second) {
            return false;
        }
        active.fetch_add(1, std::memory_order_release);
        return true;
    }

    std::optional<writer> find_writer(WGPUBuffer backing, span target, uint64_t generation) const {
        if (empty()) {
            return std::nullopt;
        }
        std::lock_guard lock(mutex);
        const auto found = owners.find(backing);
        if (found == owners.end() || found->second.generation != generation) {
            return std::nullopt;
        }
        const auto & storage = found->second;
        const auto entry = first_overlap(storage, target.offset);
        if (entry == storage.intervals.end() || entry->range != target || storage.pairs[entry->word].unknown) {
            return std::nullopt;
        }
        return writer{{storage.flags, entry->word}, backing, target, storage.pairs[entry->word].spec.rows, entry->bit};
    }

    std::optional<proof> find_pair(WGPUBuffer backing, span key, span value, uint64_t generation) const {
        if (empty()) {
            return std::nullopt;
        }
        std::lock_guard lock(mutex);
        const auto found = owners.find(backing);
        if (found == owners.end() || found->second.generation != generation) {
            return std::nullopt;
        }
        const auto & storage = found->second;
        const auto entry = first_overlap(storage, key.offset);
        if (entry == storage.intervals.end()) {
            return std::nullopt;
        }
        const auto & pair = storage.pairs[entry->word];
        if (pair.spec.key != key || pair.spec.value != value || pair.unknown) {
            return std::nullopt;
        }
        return proof{storage.flags, entry->word};
    }

    void invalidate(wgpu::Queue & queue, WGPUBuffer backing, span target) {
        if (empty() || !target.size) {
            return;
        }
        std::lock_guard lock(mutex);
        const auto found = owners.find(backing);
        if (found != owners.end()) {
            invalidate_locked(queue, found->second, target);
        }
    }

    void guard(wgpu::Queue & queue, WGPUComputePipeline pipeline, std::span<const wgpu::BindGroupEntry> entries,
               const permission * access) {
        if (empty()) {
            return;
        }
        std::lock_guard lock(mutex);
        check_untracked(owners, pipeline, entries, access, [&](owner & storage, span target) {
            invalidate_locked(queue, storage, target);
            return true;
        });
    }

    bool recordable(WGPUComputePipeline pipeline, std::span<const wgpu::BindGroupEntry> entries,
                    const permission * access) const {
        if (empty()) {
            return true;
        }
        std::lock_guard lock(mutex);
        return check_untracked(owners, pipeline, entries, access, [](const owner & storage, span target) {
            if (!storage.remaining) {
                return true;
            }
            if (!contains(storage, target)) {
                return false;
            }
            for (auto entry = first_overlap(storage, target.offset);
                 entry != storage.intervals.end() && entry->range.offset < target.end(); ++entry) {
                if (!storage.pairs[entry->word].unknown) {
                    return false;
                }
            }
            return true;
        });
    }

    bool checkpoint_for_row(WGPUBuffer backing, span row, uint64_t generation, checkpoint_copy & copy) const {
        copy = {};
        if (empty()) {
            return true;
        }
        std::lock_guard lock(mutex);
        const auto found = owners.find(backing);
        if (found == owners.end()) {
            return true;
        }
        const auto & storage = found->second;
        if (storage.generation != generation || !contains(storage, row)) {
            return false;
        }
        const auto entry = first_overlap(storage, row.offset);
        if (entry == storage.intervals.end() || entry->range.offset >= row.end()) {
            return true;
        }
        if (row.offset < entry->range.offset || row.end() > entry->range.end()) {
            return false;
        }
        if (!storage.pairs[entry->word].unknown) {
            copy = {backing, {storage.flags, entry->word}, generation, 0};
        }
        return true;
    }

    template <typename Submit>
    bool restore_checkpoint(std::span<const checkpoint_copy> copies, const wgpu::Buffer & backup,
                            const wgpu::CommandEncoder & encoder, const Submit & submit) const {
        if (copies.empty()) {
            return submit();
        }
        // Serialize the actual submission with host poisoning. A late host
        // invalidation must stay sticky even if the earlier GPU trial is discarded.
        std::lock_guard lock(mutex);
        for (const auto & copy : copies) {
            const auto found = owners.find(copy.backing);
            if (found == owners.end() || found->second.generation != copy.generation ||
                found->second.flags.Get() != copy.state.flags.Get() || copy.state.word >= found->second.pairs.size()) {
                return false;
            }
            if (!found->second.pairs[copy.state.word].unknown) {
                encoder.CopyBufferToBuffer(backup, copy.undo_offset, copy.state.flags,
                                           sizeof(uint32_t) * uint64_t(copy.state.word), sizeof(uint32_t));
            }
        }
        return submit();
    }

    void release(WGPUBuffer backing) {
        std::lock_guard lock(mutex);
        const auto found = owners.find(backing);
        if (found != owners.end()) {
            if (found->second.remaining) {
                active.fetch_sub(1, std::memory_order_release);
            }
            // Recorded dispatches and old queue submissions retain their own references.
            owners.erase(found);
        }
    }
};

} // namespace webgpu_finite_kv
