# speech.cpp browser preparation

The checked-out speech.cpp and ggml submodules are never edited in place. Source
preparation exports their selected commits, applies the ordered recipe to those
private trees, and records the original commits and patch identities in the
receipt used by the build and package tools.

`0001-external-ggml-source.patch` gives upstream's ggml source directory a CMake
cache setting and adds the opt-in `SPEECH_STATIC_ONLY` build. Upstream normally
returns from its Emscripten configuration after defining its own Worker module,
before it declares `speech-static`. This runtime needs the static library with
its prepared ggml tree so it can supply its own filesystem, JSPI exports and
WebGPU entry point. It sets `SPEECH_WASM_FAMILIES=all` explicitly because the
upstream Wasm default includes only Silero VAD. The patch leaves the upstream
defaults intact when these options are omitted.

`0002-webgpu-matmul-vec4-layout.patch` checks actual binding offsets and active
tensor strides before selecting vec4 matrix kernels, including indexed matrix
products. Nonaligned views use the existing scalar kernels. A tensor's logical
row width alone does not establish the alignment of rows in a larger cache.
The predicate lives in a private backend header so native checks can exercise
the same selection rule without a GPU. This patch is owned by this runtime and
does not change its independent upstream pin.

`0003-webgpu-buffer-address-range.patch` splits backend buffers without
overflowing `size_t` and limits each WebGPU buffer to its representable pointer
range, including the backend's synthetic base address. Device limits remain
64-bit until that range check. This keeps GPU weights in bounded buffers on
Wasm32 without narrowing model-file offsets or allocating their full size in
Wasm memory.

`0004-gguf-file-size-offsets.patch` keeps aggregate tensor data sizes and file
offsets in 64 bits while parsing metadata without weights. Individual tensors
and contiguous in-memory blobs still obey the native address space; their
padding, arithmetic and allocation bounds remain checked. File offset getters
stay wide through the speech loader's existing bounded 16 MiB transfers. The
native and Wasm test variants parse a small virtual GGUF whose aggregate payload
exceeds 4 GiB without allocating or reading that payload.

When updating the speech.cpp gitlink, match the independent ggml pin to the
new revision's `ggml` gitlink. Recheck the public API, the compiled families
and the runtime contracts against the prepared sources.

## 0005-owned-buffer-observer.patch

The prepared ggml tree at `2e0321200c448d94b3528ff69e432125967a8430` gains
`include/ggml-bicore-buffers.h` and hooks in `src/ggml-backend.cpp`.
Install `speech_bicore_set_buffer_callback_v1` once before loading in a
single-owner Wasm instance. Its synchronous callback receives device and
host totals in bytes as two unsigned 64-bit integers. It must never call
back into the runtime or throw. Clear it only after releasing all buffers
or discard the instance and its table together.

The totals count owned, nonempty ggml leaf buffers on the calling thread.
Borrowed storage and wrappers around multiple buffers are excluded. Driver
overhead, allocations outside ggml and physical memory residency are
unknown. The `speech-owned-buffers` native test combines a real CPU allocation
with synthetic device buffers exceeding 4 GiB, then checks teardown.
Remove the patch when upstream exposes equivalent live totals for both
memory classes during loading and inference.
