# Browser/WebGPU enablement patches

The user explicitly authorized the implementing agent to choose upstream patches
for this image-runtime experiment on 2026-09-24. The exception is local to
`stable-diffusion-cpp`; it does not relax llama-cpp's approval policy.

[`tools/recipe.ts`](../tools/recipe.ts) owns patch order, target scopes and reasons.
Apply only to private build-tree copies, leaving both upstream checkouts clean.
Receipts record actual patch and input/output identities. The independent
llama.cpp checkout is used only as a source for its `ggml/` subtree.

1. Model reader: avoid native thread spawning in single-threaded Emscripten.
2. Group normalization: decompose contiguous channel-divisible F32 shapes into
   existing normalization/reshape operations; retain other upstream paths.
3. WebGPU memory: report unknown device capacity, not a single-buffer ceiling.
   The **application** supplies a managed-memory budget. Allocation can still
   fail; this is not a measurement of free GPU memory or driver overhead.
4. Unsplit GGUF: metadata-only v2/v3 parsing and 64-bit file positions independent
   of Wasm address width. Avoid whole-model `size_t` accumulation, validate file
   ranges/type sizes/counts and keep per-tensor memory limits. Preserve supported
   higher-rank flattening with checked arithmetic. Synchronous random-access
   sources and the decision to disable mmap/prefetch belong to the caller.
5. GGUF stream cursor: keep the checked logical metadata position in 64 bits
   instead of calling `tellg()` before every field. Small metadata skips consume
   the existing stream buffer; large arrays still use a bounded 64-bit seek.
   This avoids libc++ buffer invalidation without loosening bounds or loading
   tensor payloads. Remove when upstream provides an equivalent buffered reader.

6. Preserve 64-bit safetensors positions in the model loader and in DGL
   single-tensor reads. Bound header and index JSON, validate names and ranges,
   and resolve local shard siblings through the file access policy. Reject a
   malformed `.safetensors` header before any whole-file Torch fallback. Reject
   missing tensors and inconsistent safetensors or GGUF groups before loading weights.
   Native model-reader tests and sparse Wasm fixtures cover both formats,
   including data beyond 4 GiB. Remove when upstream provides equivalent
   bounded parsing, offset handling and validation of complete groups.

7. Qwen timestep activation: use out-of-place SiLU under `SD_BROWSER_WEBGPU`.
   Qwen Image 2.1's BF16 first linear may run on CPU while the runner pins its
   supported SiLU to WebGPU. An in-place output retains a CPU `view_src` despite
   the scheduler copying `src[0]` to WebGPU; binding that output as a WebGPU buffer
   traps before shader execution. Keep the original activation formula, weight
   types and backend selection; only the result allocation changes. Other builds
   retain the upstream in-place path. The
   [Qwen timestep probe](../../../tests/runtimes/stable_diffusion_cpp/qwen-timestep-probe.cpp)
   checks aliasing, placement and arithmetic in the Qwen block. Remove this patch
   only after a reviewed upstream equivalent makes the mixed-BF16 placement and
   numerical regression pass. If the upstream scheduler safely relocates views,
   adapt the probe's pre-allocation no-view assertion as part of that review.

8. Allocation placement diagnostics: snapshot at most 256 BF16 weight-matmul
   operands before scheduler allocation replaces their sources, then report
   assigned CPU/WebGPU/other node counts through the existing log callback.
   Seen versus inspected counts expose the cap. Bytes count operand uses, which
   may repeat a weight; WebGPU buffer/CPU assignment is a scheduled boundary,
   not actual readback, completed execution or physical memory residency.
   The hook performs two metadata-only node scans per successful allocation,
   at most 256 support checks and bounded stack storage, even when the caller
   discards debug logs. It adds no synchronization, evaluation callback, tensor
   readback, graph rewrite or public API. The synthetic timestep probe now uses
   the production workspace and its CPU/optional WebGPU smoke checks validate
   original weight placement as well as arithmetic. Remove when an upstream
   passive allocation summary provides equivalent coverage without names/data.

9. Set WebGPU storage for source BF16 parameters before buffer allocation.
   The context option and idle DGL setting `webgpu_bf16_type` select `f32`
   (default exact widening) or `f16` (lossy conversion with possible overflow
   or underflow). Patch 0039 adds explicit `bf16` retention. A DGL precision
   change invalidates previously loaded components. CPU and quantized storage
   retain their types. Registration, strides and allocation budgets follow the
   chosen type. DGL auto-fit uses the registered destination sizes, including
   WebGPU widening. Check for overflow before adding reserved compute space,
   alignment padding and pending parameter bytes. `bf16-weights-probe.cpp` covers
   both file formats, unchanged quantization, values, 4 GiB boundaries,
   accounting and placement. Remove when upstream provides
   equivalent backend-aware loading, precision selection and checked accounting.

10. Graph traversal: replace the external GGML parent's recursive postorder walk
    with an explicit heap-backed stack. Deep dependency chains no longer consume
    the browser's native/Wasm call stack. Preserve source ordering, leaf/parameter
    classification, automatic names, shared operand use counts and compute-flag
    propagation through already-visited nodes. Allocation growth is checked and
    the temporary stack is freed on completion or growth failure. Traversal depth
    is bounded by the existing visited capacity; malformed cycles cannot grow
    the heap indefinitely. Invalid graphs retain fatal errors. No stack-size
    increase, model-specific branch or public ABI change. The test-only graph
    probe covers both traversal orders,
    a shared DAG, repeated expansion, and a 32,768-node unselected chain followed
    by compute propagation. Native CI and browser smoke run the same probe; it
    does not evaluate weights or certify image quality. Remove when the pinned
    external GGML has an equivalent non-recursive traversal passing these cases.

11. 3D convolution bias: under `SD_BROWSER_WEBGPU`, use an out-of-place addition
    for the shared 3D convolution helper. Its direct convolution can fall back to
    CPU while the runner assigns the supported bias addition to WebGPU. The
    in-place output would retain the CPU convolution's `view_src`; copying the
    addition's input does not relocate that output. Keep convolution selection,
    arithmetic and parameter types unchanged. Non-browser builds retain the
    original in-place path. Each bias output is an additional F32 tensor of the
    convolution's output shape; allocator reuse determines the peak overhead.
    The [convolution probe](../../../tests/runtimes/stable_diffusion_cpp/conv3d-bias-probe.cpp)
    checks direct, automatic and forced-F32 paths,
    with and without bias, against an independent small convolution reference.
    Native/test-variant CPU checks detect the alias before allocation. Optional
    WebGPU smoke additionally requires CPU convolution/im2col and WebGPU bias
    placement, compatible buffers and completed numerical evaluation. This is
    not trained-model VAE validation or proof of any particular browser crash's
    cause. Remove after a reviewed upstream equivalent passes the same mixed
    placement and arithmetic checks; revise the no-view assertion if an upstream
    scheduler safely relocates views instead.

12. Single-depth 3D convolution: when the automatic browser path cannot use
    `IM2COL_3D`, fold depth into channels and use supported direct `CONV_2D` for
    one sequence and one full-depth window. Require contiguous input/weights,
    equal input/kernel depth, temporal stride/dilation 1 and padding 0, F32
    input, F16/F32 weights, and backend support including buffer binding limits.
    Reshape the output back to the original 3D layout and retain patch 11's
    separate bias output. Unsupported cases, explicit direct requests and
    forced-F32 requests retain their previous paths. No new weight conversion,
    model-name branch, full im2col allocation or public API is introduced.
    Views add only tensor metadata; the direct output replaces the 3D output.
    CPU direct convolution rounds input patches to the weight type, whereas
    WebGPU direct convolution can retain F32 input, so parity is not bitwise.
    The existing convolution probe checks F16/F32 arithmetic, bias/no-bias and
    the excluded temporal, batch, backend and explicit-mode cases. CPU checks
    simulate unsupported IM2COL only during graph selection, then evaluate on
    the real CPU. Optional WebGPU checks require the real 2D operation on GPU.
    Neither CPU simulation nor small GPU graphs establish trained-model speed
    or memory use. Remove when the pinned upstream provides an equivalent
    type-preserving selection passing the same shape and fallback checks.

The smoke fixture reports byte ranges and total bytes rather than guessing from
read-call counts. Its 4 KiB chunk / 256 KiB total budget applies only to the tiny
synthetic fixture; it is not a metadata or model size limit in the core. Runtime
input size and source chunking remain caller-owned.

Real GPU numerical parity, large dispatches, all architectures and quantizations
are not certified. There is no application resolution cap, sampler selection,
GPU budget or Qwen-specific sampling policy in these patches or the bridge.

Removal criteria: replace each patch with an upstream equivalent when its same
threading/normalization/memory/large-file tests pass. Never silently skip a failed
patch, relax input hashes, or substitute a different upstream revision.

13. Offer passive runtime, model and memory snapshots while both the generation
    context and its borrowed DGL context are idle. The getters acquire their
    existing locks without waiting and reject reentry before writing any output.
    The runtime record reports current execution settings. The model record
    borrows the saved request until mutation or destruction. Memory collection
    walks live cached models only on request, deduplicates tensors and buffers
    and uses saturating 64-bit counters. Logical bytes, manager-held buffers and
    retained runner reports remain separate. `context-snapshots-test.cpp` covers
    changed settings, busy contexts, live and expired cache entries and teardown.
    The Wasm contract checks the layouts and failure atomicity. Remove when
    upstream offers equivalent passive snapshots and lifetime guarantees.

14. Opt-in graph-stage diagnostics: `sd_set_graph_diagnostics` enables bounded
    `graph-stage-v1` debug logs through the existing log callback. It is disabled
    by default. Each enable call opens a new window; each runner reports its
    first attempt after graph-cut plan resolution, including failure. Re-enable
    before another request or graph/resolution and disable after the request.
    Earlier failures retain their existing logs. Boundaries cover measurement,
    scheduler setup/reserve, weight preparation, workspace preparation and actual
    allocation, input copy, prefetch and execution. `reserve-including-sync`
    includes the scheduler's existing synchronization and size estimation; it
    does not isolate that synchronization. The consumer can timestamp callbacks;
    no native timers, added tensor walks, GPU synchronization or readbacks are
    introduced. Disabled calls only check the gate/null label, without formatting
    or callbacks. Generation behavior and arithmetic are unchanged. The existing
    callback smoke probe checks default-off, begin/end and failed-attempt gating,
    re-enabling and disabling. Its simulated attempt does not establish real
    runner timing or diagnose a trained-model stall. Remove when upstream offers
    equivalent explicitly enabled, bounded preparation/execution diagnostics.
15. Preserve source addresses and view offsets for scheduler measurement.
    Upstream assigns disjoint aligned address ranges to unloaded weights.
    The synthetic ranges alone can exhaust Wasm32 addresses. The browser
    backend can classify these weights by their zero-size external buffer and
    check alignment using the copied pointers, including null for unloaded
    weights. No storage is allocated for the mock ranges and backend
    selection policy is unchanged. The existing Qwen timestep test probe also
    checks real scheduler measurement with F16/F32 resident and unallocated
    weights, nonzero row views, unchanged `GET_ROWS` support, reservation sizes
    and source tensors. CPU checks exercise clone ownership; optional WebGPU
    checks exercise that backend's actual support predicate. This is not
    trained-model inference. Remove when upstream preserves valid address
    metadata when constructing measurement graphs.

16. Temporal pointwise convolution: when WebGPU cannot execute IM2COL_3D,
    a contiguous multi-frame 1x1x1 kernel with unit stride/dilation and no padding
    can be expressed as channel matrix multiplication plus contiguous layout
    changes. This covers H3's 24-channel post-quantization video VAE convolution
    without materializing a 3D im2col buffer. Every materialized node must pass the
    backend capability predicate; otherwise the existing fallback remains. The
    old single-frame/full-depth path, explicit direct-convolution choice and
    forced-precision branch are unchanged. Native tests exercise 40 synthetic
    type/batch/bias/fallback cases against an independent CPU numerical reference.
    These checks are not H3 inference or WebGPU performance/accuracy validation.
    The lowering becomes redundant if upstream supplies an equivalent supported
    temporal pointwise path or the backend supports the original operation.

17. Convert DGL pixels directly into checked U8 tensor storage. This avoids
    a temporary frame allocation with an assertion on failure. Check cancellation
    during conversion and again while copying independently retainable frames
    into the video result after the DGL run. Publish only a complete result.
    `h3-video-output-test.cpp` covers packing, allocation failures, retry,
    cancellation, dry runs and output lifetime. Remove when upstream checks
    cancellation and allocation failure throughout conversion and publication.

18. Ordered input for the completion-wait patch: `0019` applies against the
    source context established by `0018`. Both patch files are required by this
    reviewed patch composition. The resulting runtime uses the completion-based
    policy below; it does not retain a separate finite queue-wait deadline.

19. Completion-based WebGPU waits: remove application wall-clock deadlines for
    queue completion, buffer mapping and backend events. Map/event waits can also
    depend on queued GPU work; keeping their 30-second deadlines would move the
    same workload-dependent failure to another synchronization point. UINT64_MAX
    selects the Emdawn completion-only path already used for adapter/device waits.
    This is a single wait on the original future, not polling or resubmission.
    Wait errors, unexpected wait statuses and failed/cancelled callbacks still
    abort. Backend events now retain the callback result per recording; a late
    callback cannot access a freed event or overwrite a later recording.
    The runtime announces completion-wait-policy-v1 at device initialization.
    Callers must retain explicit cancellation/Worker termination and device-loss
    handling. This patch does not disable browser/OS driver watchdogs or force
    an unresponsive GPU to recover. All SD WebGPU profiles receive the policy;
    the separately built llama runtime remains unchanged. The complete-source
    native backend fixture records long completions, errors and callback
    lifetimes through the real SDK API declarations; it does not execute GPU work. The patch is removable when the pinned upstream implements
    equivalent completion-based waits and failure/ownership checks.

20. Single-image causal convolution: when the input has one frame, no saved
    history and the temporal kernel is three with the standard causal zero pad,
    pack only the last temporal slice and use an existing direct 2D convolution.
    Check the selected backend's support before selecting the candidate. Preserve
    history/video, multiple batches, unsupported types, explicit 3D direct mode,
    temporal stride/dilation changes and both circular flags. Spatial padding
    continues through the existing helper, including its supported fallback.
    Keep a separate bias output; no weight precision or global copy policy changes.
    `image-causal-test` compares 62 synthetic CPU conditions, each with two inputs,
    against the legacy path. This is not trained-model/WebGPU speed validation.
    Remove when upstream has an equivalent guarded lowering passing these tests.

21. Anima conditioning: separate adapter/weighting/trimming from image-dependent
    computation. Preserve structural zero-padding mass with explicit optional
    F32 attention sinks, attached before capability selection; ordinary and flash
    paths retain the same mathematical denominator. Use RunnerCache only with
    immutable condition IDs 1 to 3 assigned by DGL for one sample. Predictors
    with conditioning bindings, arbitrary weight adapters and nondefault numeric
    scales do not get reuse. Changing attention type clears the cache.
    Cache hits materialize a graph-local copy so graph-cut metadata cannot rename
    or modify persistent input tensors. Allocation failure clears and disables
    caching for that sample, then retries uncached once; other failures are not
    retried. Independent model arguments can disable caching or compaction.
    The actual Anima layer and a small actual AnimaRunner are tested with synthetic
    weights, including ownership, metadata, condition isolation and injected cache
    allocation failure.
    Remove when upstream supplies equivalent sink semantics, explicit condition
    identity, memory accounting and lifecycle/fallback contracts with regressions.

22. Same-device WebGPU tensor copies: implement the buffer's synchronous copy
    callback and the backend's asynchronous copy callback using the existing
    device queue. Accept only equal-type/equal-layout ranges on the same device,
    different GPU buffers, four-byte-aligned offsets/sizes and checked bounds.
    Refuse before encoding otherwise, preserving GGML's generic fallback. Never
    round a partial F16 tail over a neighboring tensor. The synchronous callback
    waits for completion; the asynchronous callback does not. This is an SD-only
    prepared GGML change, not a change to the separately built llama runtime.
    Extracted-source API doubles check range, ownership and queue contracts; they
    are not a WebGPU compiler, device execution or speed measurement. Remove when
    upstream has equivalent callbacks passing these contracts and real GPU tests.

23. Cache capture batching: allocate all destinations before any asynchronous
    submission, retain all owners through completion, and publish only afterward.
    Contiguous same-WebGPU-device copies share one completion boundary per capture.
    Other devices and strided spans retain their previous copy paths. Standalone
    CachedTensor::copy stays synchronous; source tensor metadata is never mutated.
    This benefits enabled Qwen prefix/graph-cut caches as well as Anima conditioning,
    but does not enable an application-disabled cache. Allocation/submission failure
    tests verify no stranded destination lifetime. This does not merge submissions:
    eight tensors still make eight queue submissions, followed by one explicit wait.
    Remove when upstream capture has equivalent completion and ownership semantics.

24. Backend-admitted bounded materialization: when WebGPU rejects the full F16
    convolution expansion or manual attention score matrix, try at most 64 output
    row/query chunks. Admit the alternative only if every introduced compute node
    is supported. Convolution preserves the full input halo and baseline F16
    expansion/matmul; attention retains all keys, masks, sinks and F32 score
    accumulation. Chained SET writes own one final output without concatenation.
    CPU, small accepted graphs, explicit direct convolutions and unsupported
    candidates retain the original path. Flash Attention is not enabled silently.
    This is not a guarantee of peak memory or device residency: allocation,
    scheduler cuts and runtime limits still matter. Native tests replay the pinned
    WebGPU capability predicate and compare real CPU arithmetic; optional browser
    smoke exercises small bounded graphs on the requested real backend. Remove
    when upstream provides an equivalent backend-aware bounded implementation.

25. Opt-in compute placement: with the existing graph diagnostics enabled, emit
    browser-placement-ops-v1 alongside the unchanged browser-placement-v1 record.
    Exclude metadata-only nodes and count assigned CPU/WebGPU/other operations,
    CPU operation kinds, current CPU-node rejection by the preferred WebGPU backend,
    and the largest logical CPU operand. The check occurs after scheduler source
    rewriting; it is not a historical rejection cause, transferred bytes, a GPU
    execution trace or timing. No tensor names/data, new waits or reads are added.
    Disabled diagnostics add only the gate check. Remove when upstream provides an
    equivalent opt-in, name-free compute-placement summary with these semantics.


26. WebGPU parameter upload batching: the image backend stages per-kernel uniform
    bytes in the existing aligned slot arena and flushes once before each existing
    command submission. Submission, throttling, profile/compute-pass boundaries,
    parameter bindings and slot reuse are preserved. The 74-slot default mirror is
    18,944 bytes at 256-byte alignment; padding trades more small transfer bytes
    for fewer API calls. Prepared-source tests exercise the live arena, dispatch
    builder and graph loop with an ordered queue double, not GPU measurements.
    CMake explicitly enables the definition on the image-only WebGPU target.
    Remove when upstream provides equivalent bounded staging and queue ordering.

27. Empty cache capture: return without a queue completion callback when no new
    runner/graph-cut outputs need saving. Segment execution and cleanup retain
    their own waits; non-empty and partially submitted captures preserve their
    completion/ownership rules. Tests include outputs in other segments, already
    pending entries, no future cut consumer, normal saves and failures. Remove
    when upstream avoids equivalent empty waits with these lifetime guarantees.


28. WebGPU softmax private-cache indexing: use each invocation's loop index for
    its existing sixteen-element cache, and branch before cache/storage reads.
    Preserve reduction order, masks, sinks and spill layout. Checked source-loop
    CPU regressions and a real-backend test-variant probe cover boundaries;
    GPU compiler/resource behavior still needs real device validation. Remove
    when pinned upstream provides the same cache and bounds semantics.
29. Browser manual-attention scale fusion: use the existing softmax parameter
    only for a supported unmasked F32 candidate. Keep multiplication after score
    accumulation, not in Q; retain original masked/CPU/rejected paths and sink
    ownership. Tests inspect the scale parameter, graph order and fallback, and
    compare numerical results. Remove when upstream admits this same fusion.
30. Qwen Image 2.1 graph-local rotary matrix sharing: prepare the common position
    permutation once and pass its row views to Q/K consumers. No persistent
    value cache, cross-generation reuse, dtype change or Flash setting change.
    Frozen-reference arithmetic, modified inputs, 32-layer graph counts and
    graph-cut planning are covered. Remove when upstream shares equivalent
    producers while retaining segment/input lifetimes.

31. Qwen Image 2.1 graph-local work reduction. The preferred WebGPU backend must
    accept each prepared modulation row and existing F32 SwiGLU operation. Share
    the four target/prefix modulation producers across layers, borrow only
    contiguous read-only input spans, and use packed or separate-projection GLU
    without materializing a separate SiLU output. Unsupported/F16/strided
    constructor cases retain the original path; multiplication outputs remain
    out-of-place. Set the model argument `qwen_image_2_1_webgpu_work=false`
    for same-artifact comparisons without disabling rotary matrix sharing or
    softmax fusion. Apply model options only while the context is idle.
    Native tests compare against the frozen pre-work-sharing block/model, change input values
    in the same storage, verify fallbacks, and execute graph cuts with independent
    per-segment allocations and cache ownership. The existing optional WebGPU
    smoke probe now executes small modulation/GLU graphs too. Remove when pinned
    upstream has equivalent guarded graph-local producers and fused activation.

32. WebGPU operation details in the existing opt-in allocation diagnostic. Append
    an operation histogram, SiLU/tanh/SwiGLU subtype counts, and largest logical
    node output. No tensor names/contents, driver timestamp queries, backend
    synchronization, or new per-step logging policy. Assigned nodes are not
    physical shader dispatch counts and output size is not peak/live GPU memory.
    Keep the old CPU fields and default-off behavior for consumers. Remove when
    equivalent upstream placement detail is available.

33. Linear WebGPU workgroup grids for row normalization, fused RMS normalization
    and multiplication, softmax, and GLU. The existing mathematical loops,
    specialization choices and bindings are preserved. Use an overflow-checked
    two-dimensional grid and uniform padding-row guards so a large logical
    domain does not need application-side shader rewriting and repeated dispatch.
    Row count is appended to the uniform record; GLU guards the group before
    multiplying by workgroup size. Small grids are unchanged. Prepared-source
    builder/coordinate tests cover limits, tails, uniform layout and u32 edges;
    the optional real-backend probe exercises more than 65,535 rows. These CPU
    contracts are not a WGSL compilation or measured GPU speedup. Remove when
    pinned upstream provides equivalent bounded grids and coordinate contracts.

34. Stable registry and device ownership. Initialize discovery once, retain the
    admitted adapter, and publish a device context once after request completion.
    Repeated registry lookups no longer reset device_count, and repeated device
    queries no longer replace live device/queue handles. Adapter/device callback
    results have independent shared ownership, with checked WaitAny/status paths;
    a callback after a failed wait cannot access a dead stack or publish a late
    result into the registry. No automatic retry, device-loss recovery or CPU
    substitution is introduced. Executable prepared-function contracts include
    repeated/concurrent queries, held buffers, feature/creation failures, missing
    and late callbacks; optional WebGPU smoke queries the live registry with
    buffers allocated. Remove when the pinned backend has equivalent discovery,
    publication, callback and handle-lifetime guarantees.

35. Comfy GGUF original shapes. Read bounded integer arrays under
    `comfy.gguf.orig_shape.<tensor-name>`, reverse PyTorch axis order and restore
    flattened descriptors only when their element count and quantized row layout
    agree. Existing multidimensional descriptors must match exactly. Reject
    duplicate, malformed and conflicting metadata; validate but ignore entries
    for tensors in other shards. Keep payload bytes, dtypes and 64-bit file
    positions unchanged. Native generic-parser fallback must not bypass these
    checks. Small self-authored GGUFs exercise production ModelLoader dimensions,
    numeric CPU loading/matmul, shard metadata and rejection; real-Wasm test
    variants expose only the corresponding synthetic probes. This is not a
    trained-model load or image-generation result. Remove when pinned upstream
    supplies equivalent bounded restoration and parser/fallback contracts.

36–39. The [BF16 retention policy](../README.md#explicit-bf16-webgpu-weight-retention)
covers kernel admission, bounded uploads, the model reader and parameter roles
together with each patch's removal criteria. The BF16 retention, weight and
browser reader tests exercise fallback, allocation and data ownership.

## 0040-owned-buffer-observer.patch

The prepared ggml tree at `3057bb66c86c46d5781e50e85462a760ba7d1feb` gains
`include/ggml-bicore-buffers.h` and hooks in `src/ggml-backend.cpp`.
Install `sd_bicore_set_buffer_callback_v1` once before loading in a
single-owner Wasm instance. Its synchronous callback receives device and
host totals in bytes as two unsigned 64-bit integers. It must never call
back into the runtime or throw. Clear it only after releasing all buffers
or discard the instance and its table together.

The totals count owned, nonempty ggml leaf buffers on the calling thread.
Borrowed storage and wrappers around multiple buffers are excluded. Driver
overhead, allocations outside ggml and physical memory residency are
unknown. The `sd-owned-buffers` native test combines a real CPU allocation
with synthetic device buffers exceeding 4 GiB, then checks teardown.
Remove the patch when upstream exposes equivalent live totals for both
memory classes during loading and inference.

## 0041-single-thread-console-output.patch

`src/core/console_output.cpp` cannot start an output thread in single-threaded
Emscripten. Dispatch progress and cursor events through an inline writer and
deliver log callbacks outside the queue lock, including when the caller requests
a worker. Native and pthread builds keep the upstream queue. The Wasm test
variant checks delivery and unregistration with queued logging requested.
Remove when upstream delivers these events without requiring a worker thread.

## 0042-live-preview-filter.patch

An application can change preview frequency during a run. Discarding a frame
in the progress callback would still pay for projection or VAE decoding.
`include/stable-diffusion.h` adds an optional `sd_preview_options_t.filter`.
`src/dgl/dgl.cpp` and `src/dgl/run_events.h` keep it with the registered
progress callback and its userdata. The filter runs synchronously with that
userdata and must obey the same lifetime and callback restrictions.

`src/dgl/ops/preview.cpp` asks the filter once per requested, interval-selected
logical step. A false result skips both noisy and denoised frames while step
progress continues. A null filter preserves the upstream interval rules.
The native `anima-context-test` exercises this path with synthetic latents,
including live changes, disabled previews, callback removal and both frame
kinds. Remove when upstream provides per-run control before preview computation
with equivalent progress and callback semantics.
