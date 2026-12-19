#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

namespace paired_q6_storage {

constexpr std::size_t body_bytes = 208;
constexpr std::size_t scale_bytes = 2;
constexpr std::size_t block_bytes = body_bytes + scale_bytes;
constexpr std::size_t pair_bytes = 2 * block_bytes;
constexpr std::size_t staging_bytes = 4096 * pair_bytes;

inline void reorder(std::span<std::byte> data, bool inverse) {
    for (std::size_t offset = 0; offset < data.size(); offset += pair_bytes) {
        auto * pair = data.data() + offset;
        std::array<std::byte, scale_bytes> first_scale;
        auto * raw_scale = pair + body_bytes;
        auto * paired_scale = pair + 2 * body_bytes;
        auto * source_scale = inverse ? paired_scale : raw_scale;
        auto * destination_scale = inverse ? raw_scale : paired_scale;
        std::memcpy(first_scale.data(), source_scale, first_scale.size());
        std::memmove(inverse ? raw_scale + scale_bytes : raw_scale, inverse ? raw_scale : raw_scale + scale_bytes,
                     body_bytes);
        std::memcpy(destination_scale, first_scale.data(), first_scale.size());
    }
}

// Pass bulk pairs and the one or two partial pairs to separate operations. The
// bound also limits the raw WebGPU readback buffer, independently of tensor size.
template <class Full, class Partial> void visit(std::size_t offset, std::size_t size, Full full, Partial partial) {
    for (std::size_t done = 0; done < size;) {
        const auto current = offset + done;
        const auto within = current % pair_bytes;
        const auto count = size - done;
        if (within || count < pair_bytes) {
            const auto bytes = std::min(count, pair_bytes - within);
            partial(current - within, within, done, bytes);
            done += bytes;
        } else {
            const auto bytes = std::min(staging_bytes, count - count % pair_bytes);
            full(current, done, bytes);
            done += bytes;
        }
    }
}

template <class Write> void set(std::size_t offset, std::span<const std::byte> input, Write write) {
    // One contiguous band per upload. Small partial writes are translated
    // without reading or replacing any of the surrounding weight elements.
    std::vector<std::byte> staging;
    visit(
        offset, input.size(),
        [&](auto physical, auto source, auto bytes) {
            auto original = input.subspan(source, bytes);
            staging.assign(original.begin(), original.end());
            reorder(staging, false);
            write(physical, std::span<const std::byte>(staging));
        },
        [&](auto pair, auto within, auto source, auto bytes) {
            struct interval {
                std::size_t logical;
                std::size_t physical;
                std::size_t size;
            };
            constexpr interval ranges[] = {
                {0, 0, body_bytes},
                {body_bytes, 2 * body_bytes, scale_bytes},
                {block_bytes, body_bytes, body_bytes},
                {block_bytes + body_bytes, 2 * body_bytes + scale_bytes, scale_bytes},
            };
            for (const auto & range : ranges) {
                const auto begin = std::max(within, range.logical);
                const auto end = std::min(within + bytes, range.logical + range.size);
                if (begin < end) {
                    write(pair + range.physical + (begin - range.logical),
                          input.subspan(source + (begin - within), end - begin));
                }
            }
        });
}

template <class Read> void get(std::size_t offset, std::span<std::byte> output, Read read) {
    visit(
        offset, output.size(),
        [&](auto physical, auto destination, auto bytes) {
            auto view = output.subspan(destination, bytes);
            read(physical, view);
            reorder(view, true);
        },
        [&](auto physical, auto within, auto destination, auto bytes) {
            std::array<std::byte, pair_bytes> pair;
            read(physical, std::span<std::byte>(pair));
            reorder(pair, true);
            std::memcpy(output.data() + destination, pair.data() + within, bytes);
        });
}

} // namespace paired_q6_storage
