#pragma once

#include <webgpu/webgpu_cpp.h>

#include <cstddef>
#include <cstdint>

extern "C" uint32_t lcb_qwen4_t1_bulk_register(WGPUDevice device, const void * commands, uint32_t count);
extern "C" int lcb_qwen4_t1_bulk_encode(uint32_t id, WGPUComputePassEncoder pass, uint32_t first, uint32_t count);
extern "C" void lcb_qwen4_t1_bulk_release(uint32_t id);

namespace webgpu_qwen4_bulk {

// This native record is copied by the existing Emdawn JavaScript library.
struct command {
    WGPUComputePipeline pipeline;
    WGPUBindGroup group;
    uint32_t x;
    uint32_t y;
    WGPUBuffer indirect;
    uint64_t indirect_offset;
};
static_assert(sizeof(void *) == 8 && sizeof(command) == 40 && alignof(command) == 8 && offsetof(command, group) == 8 &&
              offsetof(command, x) == 16 && offsetof(command, y) == 20 && offsetof(command, indirect) == 24 &&
              offsetof(command, indirect_offset) == 32);

} // namespace webgpu_qwen4_bulk
