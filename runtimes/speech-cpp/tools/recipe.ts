import type { Patch } from '#tools/source/patches';

export type SourceSelection = { include?: readonly string[]; exclude?: readonly string[] };

/** Keep the runtime and its independent ggml checkout separate. */
export const sourceSelections = {
  // The static library has no dependency on the upstream CLI or Wasm frontend.
  speech: { include: ['CMakeLists.txt', 'VERSION', 'include', 'src'] },
  ggml: { exclude: ['.github', 'docs', 'examples', 'tests'] },
} as const satisfies Record<'speech' | 'ggml', SourceSelection>;

export const patches: readonly Patch[] = [{
  file: '0001-external-ggml-source.patch',
  target: 'speech',
  reason: 'Build speech-static against the independently pinned ggml and leave the Wasm entry point to the runtime.',
  files: ['CMakeLists.txt'],
}, {
  file: '0002-webgpu-matmul-vec4-layout.patch',
  target: 'ggml',
  reason: 'Use scalar matrix kernels when binding offsets or active tensor strides cannot address vec4 elements exactly.',
  files: [
    'src/ggml-webgpu/ggml-webgpu.cpp',
    'src/ggml-webgpu/ggml-webgpu-shader-lib.hpp',
    'src/ggml-webgpu/ggml-webgpu-mul-mat-layout.hpp',
  ],
}, {
  file: '0003-webgpu-buffer-address-range.patch',
  target: 'ggml',
  reason: 'Split weight buffers without size_t overflow and keep GPU buffer offsets within the native pointer address range.',
  files: ['src/ggml-backend.cpp', 'src/ggml-webgpu/ggml-webgpu.cpp'],
}, {
  file: '0004-gguf-file-size-offsets.patch',
  target: 'ggml',
  reason: 'Keep GGUF logical data sizes and file offsets uint64_t while retaining native bounds for actual tensor and blob allocations.',
  files: ['include/gguf.h', 'src/gguf.cpp'],
}, {
  file: '0005-owned-buffer-observer.patch',
  target: 'ggml',
  reason: 'Report live owned GGML buffer bytes during loading and execution without GPU synchronization.',
  files: ['include/ggml-bicore-buffers.h', 'src/ggml-backend.cpp'],
}];
