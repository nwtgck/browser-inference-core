# Anima image performance changes

The image runtime applies the following patches to its private copy of the
pinned upstream source. The llama runtime has an independent source and build.

* `0020` selects a single-image causal convolution only with no frame history,
  compatible temporal shape/stride/dilation, supported operations, and no temporal
  wrap induced by both circular-padding flags. It packs the selected weight slice
  and retains the existing fallback.
* `0021` separates adapter preparation from cross-attention padding. Structural
  zero positions retain their normalization mass through explicit softmax/flash
  sinks. Arbitrary weight adapters keep physical padding.
* DGL assigns sample-local IDs to immutable predictor leaves without
  conditioning bindings. The first three IDs are eligible for RunnerCache.
  Arbitrary weight adapters and nondefault numeric scales disable reuse.
  Cache writes commit after successful computation. Allocation failure
  disables caching for that sample and retries ordinary computation once.
  Other errors propagate immediately.

Use the `model_args` string option to set `anima_context_cache=false` and
`anima_compact_context=false` independently. Changing the attention type
clears saved contexts. For three 1024-by-512 F32 conditions, retained raw
values occupy at most 6 MiB.
Graph-local copies and allocator reservation are additional.

Native tests use deterministic synthetic weights, a real small AnimaRunner,
a DGL predictor and RunnerCache. They do not establish trained-model output quality,
GPU timing, WebGPU device-loss behavior, or Wasm build success. See
[verification](../../../docs/verification.md) for the native and packaged-runtime
checks and their boundaries.

Unconditional CONT removal, per-layer Anima KV caching and preview callback
changes remain outside this implementation unit. The subsequent WebGPU transport
and bounded Qwen convolution/attention changes are described in
`webgpu-image-performance.md`.

Cache hits copy the small saved condition into a graph-local contiguous output.
This deliberately preserves a memory boundary: graph-cut naming and scheduler
bookkeeping must not modify a persistent tensor's metadata. The native runner
regression checks that the saved tensor keeps its cache name across repeated calls.
