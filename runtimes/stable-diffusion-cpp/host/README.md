# Thin host bindings (ABI 3)

Import `attachCore`, `schema`, and `mountReadOnlyFile` from
`browser-inference-core/stable-diffusion-cpp/host`.
Instantiate a chosen `profiles/<profile>/<variant>/core.mjs` factory yourself,
then call `attachCore(module, schema, { suspension: 'asyncify' })` for Asyncify
or `{ suspension: 'jspi' }` for JSPI. Do not invoke suspending raw exports
without the appropriate Promise bridge.

The helpers have no model singleton, Worker, catalog, download, storage, thread,
sampler, memory-budget, or generation policy. Functions and record
layouts in the pinned public SD header are generated; the compiled schema fingerprint
must match. `api` calls normalize pointers and 64-bit integers to bigint, serialize
native access, and preserve upstream defaults and results. The compiled
fingerprint selects a target's compiler-derived layouts and constants from the
catalog. Scalar/pointer functions use their original C exports; only by-value
record functions need ordinary native bridges.

ABI 3 describes this wire convention, not compatibility between upstream API
revisions. A matching schema and Wasm can still require changes in the caller
when a function signature, record field, ownership rule, or field unit changes.

The image manifest's `capabilities.bf16WeightRetention` identifies builds exposing
`await core.api.sd_browser_bf16_retention_version()`, which returns `1` for this
browser policy. Check the source-bound capability and the generated API/version
before setting the string option `webgpu_bf16_type` to `"bf16"` on the context
options. The default `"f32"` widens source weights and `"f16"` explicitly narrows
them. Use the same key with `sd_dgl_ctx_set` to update an idle DGL context.
Changing this setting invalidates cached components. It does not change source files,
other parameter types, activation precision or the runtime profile. The version
reports compiled functionality, not successful execution on a device or proof
that a complete model fits. The separate model-IO capability bits remain `7`.
Package validation also requires the same ordered kernel, bounded upload,
bounded reader and explicit retention patch hashes in every source-bound profile
and variant; the version getter alone does not establish this capability.

## Generation and ownership

1. Obtain opaque options with `sd_ctx_opt_create`, `sd_img_gen_opt_create` or
   `sd_vid_gen_opt_create`. For every `sd_opt_set_*` call check the return value
   against `core.constant('SD_STATUS_OK')` (zero). Use `core.utf8` for keys and strings
   and `core.free` for those allocations after the setter returns. Pass `bigint`
   to `sd_opt_set_int`, including for seeds and the image-pixel dimensions
   `vae_tiling.tile_size_w` and `vae_tiling.tile_size_h`. The pinned
   [C API guide](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/guides/c_api.md) lists keys
   by option type. A failed setter preserves the previous value. Leave
   `sample.method` and `sample.scheduler` unset for model defaults.
2. Use `core.allocPointer()` for each out-parameter of `sd_ctx_create`,
   `sd_generate_image` and `sd_generate_video`. Check the status, then read the
   handle with `core.readPointer(slot)`. On failure copy `sd_get_last_error()`
   with `core.readUtf8` before another native call. Free the slot with `core.free`.
   Model loading normally happens on first use. An idle, reusable context also
   supports `sd_ctx_preload_models`.
3. A successful generation returns an independently owned `sd_result_t`.
   Iterate `sd_result_get_image_count` with `bigint` indices. Each
   `sd_result_get_image` returns a borrowed U8 tensor with dimensions
   `[C,W,H]`, contiguous dimension first. After checking the non-null pointer
   from `sd_tensor_data`, use `core.copyBytes(pointer, size)` with the size from
   `sd_tensor_byte_size` to keep the pixels after releasing the result.
   Reacquire any Wasm view after an awaited call
   that could grow memory. The first `sd_result_get_video` materializes a
   contiguous U8 `[C,W,H,T]` tensor and returns a borrowed `sd_video_t` pointer.
   Check it for null before reading fields. `sd_result_get_generation_info`
   returns the UTF-8 DGL program. Replay also requires the original host inputs.
   Pass that program to `sd_get_generation_metadata` for inferred JSON metadata.
   The returned JSON can be `{}` when no image parameters can be inferred.
4. Release the result with `sd_result_free`. To keep an image or video tensor
   independently, first call `sd_tensor_retain` and later pair that reference
   with `sd_tensor_free`. Never free borrowed output pointers. Use
   `sd_opt_free` for options once their consuming call returns, and
   `sd_ctx_free` for the context before releasing its model files.
   `sd_upscale` uses the same result lifetime and `sd_upscaler_free` releases
   the separate upscaler handle.

For image inputs, `sd_tensor_create` copies exactly the supplied number of
bytes. Use interleaved U8 pixels and a signed 64-bit shape array in
`[channels, width, height]` order. Set `init_image` or `mask_image` with
`sd_opt_set_tensor`, and `ref_images` with `sd_opt_set_tensors`. The options
retain the tensors on success, so the caller can release its own handles
with `sd_tensor_free` after the setter returns.

`sd_ctx_get_dgl_ctx` borrows a DGL context from its generation context. Both
share component caches, progress and file access callbacks. Run scripts and
generation one at a time. Release separately created DGL contexts with
`sd_dgl_ctx_free` and script results with `sd_dgl_result_free`. A tensor
borrowed from a script result also needs a retain to outlive its owner.
Register `sd_ctx_set_file_access_callback` while idle to accept or reject
model reads, ordinary reads and writes by path.

## Callbacks and previews

Use `core.addCallback` with the generated callback name. Register and clear
callbacks while idle and remove table entries with `core.removeCallback` only
after unregistering them. The module-wide `sd_set_log_callback(callback, data,
use_output_thread)` delivers inline on single-threaded Wasm even when queued
output is requested. Use `sd_ctx_set_progress_callback(ctx, callback, data,
options)` for context-local generation and script events. A null options pointer
uses defaults. Otherwise allocate a zeroed `sd_progress_options_t` and configure
its nested `preview` with `fieldAddress` and `setField`. Registration copies
the options. Check its returned status.

For live preview control, set a mode, request denoised frames and use an
interval of one. Register an `sd_preview_filter_cb_t` in `preview.filter`.
The filter receives the logical step and the progress callback's user data.
Return 1 to decode a selected frame or 0 to skip it. The filter can read the
latest host settings without entering a busy context. Leave the pointer zero
to use only the configured interval. Keep both callbacks registered until
the context is idle and the registration is cleared or replaced.

Progress strings, payloads and frames are borrowed for the callback duration.
Read `completed` and `total` as signed 64-bit counters. Zero total means unknown.
Only interpret non-null `stage_data` for a recognized stage. Sampling uses
`sd_sampling_progress_t` with denoised and noisy frame lists. Counted loading
uses `sd_loading_progress_t` with a 64-bit byte count. A callback must run
synchronously, catch its own errors and avoid overlapping `core.api` calls.

Prepare `createAbiCaller({ module, schema, suspension, gate: undefined })`
once before starting work. Its `callSync` checks the synchronous export list.
During a progress callback use `callSync` with `sd_tensor_type`, `sd_tensor_rank`,
`sd_tensor_dim`, `sd_tensor_byte_size` and `sd_tensor_data` to inspect a valid
borrowed frame and copy its pixels before returning. Check the rank before
querying individual axes. To keep the tensor instead, call
`callSync({ name: 'sd_tensor_retain', args: [frame] })`.
Request cancellation with `sd_cancel_generation`
(context and mode) or `sd_dgl_ctx_cancel` (DGL context). After the operation
settles, inspect and release retained tensors through `core.api`.
A Worker receiving no events while native code runs cannot accept a cancellation
message; the caller can terminate that Worker, or explicitly design a shared
control mechanism. The core does not choose for the caller.

## Large files

`mountReadOnlyFile(core, path, { size, read(destination, offset) }, { maxChunkBytes })`
accepts safe-integer byte positions independently of Wasm memory size. It caps each
read, retries short reads, rejects async reads and mmap, and never allocates the
whole model. The caller owns file handles, locking, consistency, storage, and
unmount timing. Unmount only after every native context using the file is freed.
A FileReaderSync + Blob.slice adapter, OPFS sync handle, or another synchronous
range source can implement `read` without changing this package.

The browser image loader preserves 64-bit GGUF metadata offsets and does not use
ggml's aggregate-size_t parser. Files above 4 GiB need not be sharded. This is not
a promise that all large models fit: each tensor, allocation, working graph,
WebGPU binding, and device budget must still fit. wasm64 enlarges the linear
address space, not GPU limits. Models requiring independent components still need
all component files and any shard siblings mounted. Accepted types follow the selected upstream ggml;
FP8 and custom SD fork types are not supplied by this compatibility build.

## On-demand observation

The public SD functions include image and video capability probes, model
version, system information and `sd_list_devices`. Model queries may open
files. Query them through `core.api` while the core is idle. The
system/device calls can initialize the backend registry on first use; they are
not a lightweight polling protocol. `core.busy` describes this host binding's
pending native call, and `module.HEAPU8.byteLength` is allocated Wasm linear-memory
capacity, not live heap use or GPU memory.

`sd_ctx_get_runtime_info`, `sd_ctx_get_memory_info` and `sd_ctx_get_model_info`
take a context, caller output record and its byte size. Allocate with
`allocRecord` and pass `BigInt(core.recordSize(recordName))`. They return a
success flag (`1` or `0`). Null, undersized or busy-context requests leave output
untouched. Each record includes `struct_size` and `version`. Use the compiled
record layout matching the schema fingerprint. The generation context and
its borrowed DGL context must both be idle.

`sd_runtime_info_t` version 2 reports current execution settings and the
number of live cached model entries. `sd_model_info_t` version 1 describes
the saved request. Replacing the request with `sd_ctx_set_model_options`
preserves existing execution settings, callbacks and the component cache.
The requested settings can therefore differ from the active settings.
Pointers, including strings and embeddings, are borrowed and read-only until
the next context mutation or destruction. Copy needed values immediately
and free only the caller's output record.

Memory information does work only when requested and does not synchronize GPUs,
read tensors back, refresh caches or enable continuous instrumentation. It reports
three distinct categories: unique registered tensor logical bytes; manager-held
buffer-handle sizes split by host/non-host; and runners' last published retained
workspace/cache reports split by CPU/non-CPU/unknown backend device. uint64 byte
sums remain bigint on wasm32; `saturated` marks overflow. Do not add these columns
into a total. Aliased handles can overlap and runtime reports may be stale.
Mapped buffers include those held in parameter blocks and retained device
mappings. CPU file mappings outside parameter blocks, file buffers, other
allocators and driver costs are excluded. These figures are
not physical VRAM, free GPU memory or peak usage. The getters inspect the cache only on request.

## Opt-in graph-stage logs

Register a log callback, then call `await core.api.sd_set_graph_diagnostics(1)`
while the runtime is idle before the request to inspect. In a `finally` block,
after that native request has settled, call
`await core.api.sd_set_graph_diagnostics(0)`. These module-global diagnostics
start disabled; callbacks must not re-enter a native operation. Each enable
call opens a new observation window, including when already enabled. Each
runner logs only its first attempt after graph-cut plan resolution in that
window. Enable again before another request or a changed graph/resolution.
This bounds repeated denoiser-step logging; failures before plan resolution
remain outside these markers.

Debug messages use `graph-stage-v1 runner=... stage=... event=begin|end|failed`.
Receiver timestamps can locate a long measurement, weight preparation,
workspace allocation, input copy or execution interval. `workspace-reprepare`
covers a possible remeasurement and capacity checks; `workspace-allocate`
covers the actual workspace allocation call. `reserve-including-sync` includes
the scheduler's existing synchronization, graph splitting and allocator size
estimation, without distinguishing those internal operations. A last `begin`
without an `end` locates an unfinished interval, not proof of a deadlock.

No native timers, additional tensor walks, GPU synchronization or readbacks are
added. With diagnostics disabled, boundary helpers only check the gate/null
label and perform no formatting or callback work. Enabled logging has callback
overhead and is not a performance benchmark. This API requires an artifact built
with the graph-stage capability. Check the selected schema and exports before using it; artifacts without that capability cannot provide graph-stage diagnostics.

## Public GGML control

The generated schema includes supported public declarations from pinned `ggml.h`,
`ggml-backend.h`, `ggml-cpu.h`, `ggml-alloc.h` and `gguf.h`. The caller can create
contexts/tensors/graphs, choose a backend, allocate buffers, upload inputs, compute,
download results and release resources without adding runtime-specific probes.
Complete public records such as `ggml_init_params`, `ggml_cplan`, device properties,
tensor/type traits and `gguf_init_params` use compiled layouts. Enumerated constants
and selected numeric macros are included in target metadata. Query the
`GGML_ROPE_TYPE_*` modes, `GGML_MROPE_SECTIONS` and `GGML_N_TASKS_MAX` with
`core.constant` when constructing graphs. The functions and exclusion list
describe the supported surface and explicit omissions.

Use `ggml_add1` or `ggml_add1_inplace` to add one F32 scalar to a supported
quantized CPU tensor, such as a Q8_0 row. The general `ggml_add` CPU kernel
for quantized inputs requires the second tensor to match the first tensor's
shape. The in-place operation writes the result into the original storage.

For operations that write files, use `core.module.FS.mkdirTree(directory)` to
prepare an output directory. List the results with `FS.readdir(directory)`,
check the byte count with `FS.stat(path).size` and read with `FS.readFile(path)`.
Remove completed outputs with `FS.unlink(path)` when they are no longer needed.

Pointers, byte counts and dimension integers follow the generated schema: pointers
and `size_t`/`int64_t` use bigint on both Wasm widths. By-value records use caller-owned
storage; a returned record adds an output pointer as the first argument. All calls
remain serialized by the host helper. Native callbacks keep their original pinned
C signatures and must not re-enter a pending host-helper operation.

The caller owns context/graph metadata, backend and buffer lifetimes. Keep graph
inputs/outputs and callback table entries alive until computation settles; release
backend buffers before their backend/context owners. Registry loading and graph
mutation are explicit caller operations, not automatic generation instrumentation.

Query devices explicitly while idle. Registry loading and property queries may
initialize native backend state; device memory values retain their backend's
meaning and must not be advertised as accurate free GPU memory. They do not
start an automatic sampler or add generation instrumentation.

`gguf_init_from_file`, `gguf_init_from_buffer` and `gguf_init_from_callback` accept
a caller-allocated `gguf_init_params` record through the by-value record bridge.
The caller owns the source, any returned GGML context and synchronous callback
lifetime. Use `gguf_free` for the GGUF context; strings, arrays and tensor-shape
pointers returned by getters are borrowed until that context is freed. Before a
typed `gguf_get_val_*`/array getter, check the key's type and bounds: mismatches
can trigger native abort. The generic GGUF API has its upstream allocation and
address-width limits; it does not replace the large-file model-reader contract
above. `ggml_set_abort_callback` is module-global and returns the previous
callback pointer; manage JS callback-table lifetime yourself and never throw
across the native boundary.

## Node ABI contract probe

The compiled `test` variant supports a Node-only ABI probe with synthetic
data. From the repository root, point `output` at the build's output root.

```sh
node --experimental-wasm-jspi tests/runtimes/stable_diffusion_cpp/node-core-contract.mjs "$output/build/wasm/webgpu-wasm32-jspi/test" jspi 4 --arithmetic
node tests/runtimes/stable_diffusion_cpp/node-core-contract.mjs "$output/build/wasm/webgpu-wasm32-asyncify/test" asyncify 4 --arithmetic
```

Use a Node version with JSPI support for the first command. Pass `8` for a wasm64
build. The directory must contain `runtime/core.mjs`, `runtime/core.wasm` and its
matching `generated/schema.mjs` and `generated/functions.mjs`. The probe
checks opaque options, result cleanup, BF16 defaults, context snapshots,
64-bit counters, tensor ownership, DGL execution and callback cancellation.
The optional arithmetic checks use CPU synthetic data. This probe forbids
GPU API access and leaves browser-smoke provenance untouched.
