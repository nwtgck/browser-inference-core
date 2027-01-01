# Accepted upstream exceptions

Read [AGENTS.md](AGENTS.md) before changing an exception. This is an inventory of
existing, deliberately limited deviations, not permission to add another one.
The original reason for carrying source patches was required multimodal
performance, not general feature expansion. The project owner decides which
requirements justify upstream maintenance work.

The vision/audio patches take the pristine pinned upstream tree as input;
neither depends on a TTS-generation copy. Other accepted overlays compose only as
specified below. The runtime source gitlink selects the upstream revision.
Re-evaluate compatibility at each pin update rather than treating a revision or
these workarounds as permanent.

## Compatibility at llama.cpp `43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100`

Earlier revisions below record the origins of individual exceptions.

- For Flash Attention, use the upstream path and tensor key to compute the
  available tile sizes. Include the batch count in the parameter block.
  Flatten two-dimensional workgroup IDs in both scalar and split vector
  kernels and reject padding groups before any storage access. Optional
  one-dimensional kernels must fit the device's dispatch limit. Recheck
  both shader families and the split reduction when changing this layout.
- The upstream two-input `TOP_K_MASK` now runs on WebGPU. Only the extended
  form with scores uses the ranked QSA handler. Test the two-input path
  across the 4,096-key boundary and keep the extended path's input and
  scratch checks separate. Retire the extra handler when upstream can
  express the same ranking and tie rules.
- Inkling keeps the upstream `OUT_PROD` path and its placement probe.
  For selected [matrix fallback shapes](#packed-row-views-in-the-inkling-graph),
  put the transposed bank on the right for the F32 small-K matrix path.
  A single reader also permits a WebGPU depth blend. Keep the transpose
  for shared loop banks and use the upstream operands outside that scope.
  With BF16 states, follow upstream normalization and row selection.
  Gathering BF16 states early would promote them to F32 before normalization.
- WebGPU supplies a copy hook and device-specific buffer types. Keep
  checks for aliases, resource bounds and usages in the upstream hook.
  Limit paired Q6 and HC storage to their owning device. Check discrete and
  integrated GPU selection, cross-device fallback and the accumulator type
  of indexed F32 products in both ordinary and profiling builds.
- Gemma 4 constructs its per-layer projection in the first layer. Split the
  projection at that point only and keep the upstream contiguous layout on
  the unsplit path. Tensor-backed media embeddings count as embedding input
  for both Gemma 4 and the token-only Qwen4 paths.
- Preserve upstream KV offload parameters in the hybrid indexer. Initial
  scheduler reservation may replace memory after resolving flash attention.
  Bind the compact QSA pool only after that reservation. Check reset and
  state round trips against the ordinary layout.
- Scheduler inputs carry per-split transfer information. Both ordinary and
  frozen execution must use the copy for that split and skip inactive transfers.
  A frozen stage records the generation of the shared allocation pool. Growth
  by a sibling scheduler invalidates the stage even if the owner has since
  refreshed its own allocations. Fall back to ordinary scheduling when a
  reservation no longer fits or the recorded bindings are stale.
- The guarded Qwen4 decoder requests an extra recurrent slot through private
  memory parameters. The model's virtual memory factory retains its upstream
  signature and layer filters. Only the supported hybrid indexer can use the
  compact pool. Layout fingerprints must use the same row widths as state
  writes for the requested flags. Only a byte-counting writer may skip data.
- The native scheduler and provider fixtures check allocation reuse, split
  transfers and output types. The QSA comparison covers dense masks and
  ordered row lists. Recheck both Wasm configurations for the ordinary and
  profiled WebGPU paths. These checks do not measure device throughput.
  Retire the corresponding hooks when upstream provides equivalent frozen
  execution or compatible compact state handling.

## Paired prefill activation bounds

`ggml-webgpu-paired-column-bounds.patch` targets the WebGPU selector at
llama.cpp `79513e8fbb9d1d668b5d5f085789576aa077b061` in both configurations.
It supersedes earlier tail-selection descriptions below. The paired loader
can encounter an incomplete final group of 32 activation columns. WGSL
evaluates both arguments of `select` and an out-of-bounds read is a dynamic
error. For example, the Q4_K projection with K=19968, M=6656 and N=98 binds
exactly 98 columns even though four groups span 128.

- Keep the public tensor extent, dispatch geometry and accumulation order.
  Use the existing guarded pair variants for incomplete 32-column tiles,
  including Q4_0, Q4_K, Q6_K and Q8_0. Keep Q4 four-value staging's existing
  guard. Incomplete long-down Q6_K four-value tiles share the existing
  guarded four-value variant. Complete tiles retain their previous keys.
- No public setting selects a tail loader. Padding every activation would
  require new allocation and binding contracts. Deferring the fix would
  retain invalid reads. The exception relies on complete K tiles, the
  existing paired-shader cache keys, and guarded loads for both staging
  widths. Recheck these assumptions when updating the pin or changing tile
  dimensions.
- The provider matrix tests alternate full and partial dispatches in one
  cache, check exact binding sizes and offsets, and inspect the emitted
  activation loads. They cover host selection and encoding. Device execution,
  numerical results and throughput require separate GPU testing.
- Retire this selector change when every supported paired loader safely
  handles exact-size activation bindings without it.

## Non-paired prefill tile bounds

`ggml-webgpu-matmul-tile-bounds.patch` covers the shared-memory loaders
at `79513e8fbb9d1d668b5d5f085789576aa077b061`. A value masked to zero by
WGSL `select` still evaluates its storage read. For example, a Q8_0
projection with N=33 stages 64 columns from a 33-column activation.

- Resolve inactive indices to the start of the current batch before
  loading. Keep the existing zero mask, type conversion and dot order.
  The floating-point expert path uses its own copy of the weight loader
  and the start of the gathered token row for a short K tile. The
  interleaved BF16 fallback redirects inactive rows within the same
  packet layout. No selector, dispatch, binding size or cache key changes.
- The public API cannot choose a different address calculation. Padding
  all tensors would change allocation, view and binding requirements.
  Recheck derivation of the grouped template, expansion order, four-value
  alignment and the packed shapes with complete tiles or earlier guards
  when updating the pin. The interleaved layout assumes K=8192.
- Native provider tests inspect the instantiated loaders and cache reuse
  across complete and partial tiles. They do not execute GPU instructions
  or measure throughput. Remove this patch when upstream protects these
  loads before dereferencing exact-size bindings.

## Wide Q4_K prefill on Apple devices

`ggml-webgpu-q4-wide-split.patch` adjusts existing provider decisions at
llama.cpp `79513e8fbb9d1d668b5d5f085789576aa077b061` in both WebGPU modes.
It requires fixed 32-lane subgroups, no subgroup matrix path, a 1024-thread
workgroup limit and a matching X dimension.

- At K=6656, M=19968 and N=128 the matched Q4_K split SwiGLU uses the
  ordinary gate and up projections followed by GLU. Each projection
  keeps one 8 by 4 accumulator array per lane. The fused kernel keeps two.
  The scheduler has already allocated both intermediates. Separating them
  adds two dispatches and writes and reads two 9.75 MiB results per layer.
- At K=19968, M=6656 and N=98, 127 or 128 the contiguous, default precision
  Q4_K down projection may reuse the existing four-value staging shader
  with the same output tile and guarded column loads. This applies to any
  matching weights, independent of their scale codes. Other column counts, Q6_K
  weights and other devices retain their existing choices.
- Public settings cannot select staging or fusion per shape. Reusing these
  kernels avoids adding a shader or changing model storage. On an Apple
  GPU the separate projections were faster in paired tests on real weights
  with identical output bits. The measured scope was the FFN operation.
  Whole-model throughput and driver memory usage can differ by device.
- Native matrix and prefill tests cover the device and shape guards,
  pipeline reuse, bindings and grids. Recheck scratch lifetime, GLU width
  and the four-value shader's accumulation order and bounds on updates.
  Remove the exception when the upstream provider handles these shapes
  as efficiently or the existing paired projection can replace the split.

## Four-value staging for 1536-wide Q4_0 prefill

`ggml-webgpu-q4-zero-1536-k4.patch` applies to both WebGPU modes at llama.cpp
`79513e8fbb9d1d668b5d5f085789576aa077b061`. It depends on the existing Q4_0
four-value tile and the Apple device check in `ggml-webgpu-q4-wide-split.patch`.

- Select that tile for contiguous K=1536, M=6144 or 12288, N=128
  projections with default precision and no source scales. The existing
  single-matrix, type, layout and resource checks still apply. Keep the
  existing fusion decision and intermediate storage.
- Public settings cannot select the staging width for individual matrices.
  Keeping the two-value tile remains the fallback. The four-value tile
  reduced time in paired tests of these feed-forward layers on one Apple
  GPU with bit-identical outputs. The larger shape requires a full block
  of output columns, which some graphs prune before reaching that layer.
  Model throughput and other adapters were outside the comparison.
- Native matrix tests cover device limits, neighboring sizes, precision,
  strides, cache reuse, bindings and dispatch. Recheck the tile's lane order
  and resource requirements on update. Remove this choice when upstream
  handles the two projections as efficiently.

## Two-row subgroups for the long Q4_K down projection

`ggml-webgpu-q4-long-down-wg64.patch` applies to both WebGPU modes at
llama.cpp `79513e8fbb9d1d668b5d5f085789576aa077b061`.

- Only the aligned, unbatched Q4_K projection with K=19968, M=6656 and
  one column on fixed Apple SG32 uses this variant. It keeps the packed
  accumulator, reduces each subgroup's share from eight rows to two and
  uses two subgroups per workgroup. Require room for a 64-thread X
  dimension and 1664 workgroups. The previous packet stays available.
- Public settings cannot select the rows per subgroup. Paired tests on
  real weights from two models found lower GPU time for this projection
  and identical output bits. Other drivers may trade the extra parallelism
  for more activation reads. This comparison covers one operation.
- This depends on the long-projection selector and the workgroup limit
  exposed by `ggml-webgpu-q4-k-full-rows.patch`. Native subgroup tests
  check the cached shape, neighboring layouts and the encoder grid. Recheck
  the row mapping, partial subgroup handling and cache separation after
  updates. Remove when the default selector matches this throughput.

## Two-row subgroups for single-token Q4_K and paired Q6_K projections

`ggml-webgpu-qwen4-projection-wg64.patch` applies to both WebGPU modes at
llama.cpp `79513e8fbb9d1d668b5d5f085789576aa077b061`. It builds on the
complete-row Q4_K selector, the two-row long Q4_K down projection, paired
Q6_K storage and the indexed Q4_K SwiGLU vector load.

- On fixed Apple SG32, use two subgroups per workgroup and two rows per
  subgroup. Limit dense projection changes to the existing complete Q4_K
  rows (K4096/M2048 and K2048/M8192 or M12288) and unbatched paired Q6_K
  (K2048/M12288 or M248320). Require the grid to fit in one dimension.
  Retain the previous tiles for the temporary single-column views used to
  construct four-column verification pipelines.
- The fused K2048/M512 gate and up projections use the same tile for the
  aligned, packed single-token path with eight routed experts. Check that
  the two-dimensional grid can hold 1024 workgroups. Keep the previous
  scalar-weight fallback on rejection. Preserve block storage, per-lane
  calculation order, partial-subgroup handling and the existing buffers.
- Public settings cannot tune these dispatches individually. Rebinding the
  six shapes together in paired single-token sequences on one Apple GPU
  reduced wall time and preserved all output logits. Smaller tiles increase
  activation reads. Keep the previous selectors if other devices regress.
  The measurement does not cover cold pipeline creation or longer prompts.
- Native tests check both providers, pipeline reuse, encode grids, binding
  changes, device limits, four-column selection and other adapters. Recheck
  subgroup geometry, cache keys and replayed grids on updates. Remove when
  upstream tiles provide equivalent throughput on these shapes.

## Ordered Q4_K projections for the shared SwiGLU expert

`ggml-webgpu-q4-shared-ordered.patch` applies to both WebGPU modes at
llama.cpp `79513e8fbb9d1d668b5d5f085789576aa077b061`. It depends on the
shared SwiGLU matcher, four-value staging and optional pipeline cache.

- Replace the matched K=2048, M=512, N=128 fused operation on fixed Apple
  SG32 with two projections and a separate SwiGLU. Require 1024 invocations,
  a 1024-wide workgroup, three available uniform slots and disjoint bindings
  for both existing intermediate tensors. Writing and reading the two
  256 KiB results adds traffic. There is no additional tensor allocation.
  Recheck the graph and bindings after pipeline creation. Keep the fused
  path for unsuitable resources or rejected optional pipelines. Standalone
  projections, shorter inputs and single-token decoding are unchanged.
- GGML can now reuse either projection buffer for the split SwiGLU result.
  When the result shares that storage, keep the fused shader. The native
  fixture checks this with the default allocator and separately reserves
  both projections during allocation to exercise the disjoint path.
  The earlier timing comparison below does not cover in-place allocation.
- Public settings cannot select a projection's summation order. On the
  tested Apple GPU, cancellation probes and isolated inner products showed
  that the fused M32 tile sums adjacent K terms in reverse order in rows
  one through three modulo four. Reorder both operands accordingly in the
  split projection. Paired tests on three layers matched every output bit
  and reduced time for these operations. Compiler reassociation can vary
  across drivers. This comparison does not establish model throughput.
- Native transfer tests check reentrant mutation, shader rejection,
  overlap, adapter limits, cache reuse, bindings, grids and uniform data.
  Recheck the fused tile's numerical behavior and scratch lifetime on
  updates. Remove this path once the fused implementation matches its
  performance or the observed order no longer applies.

## Model memory placement policy

- **Scope.** `llama-bicore-memory-placement.patch` accepts a memory placement
  preference in the model-load parameters. Balanced is the default. Models
  without a placement-specific implementation keep their ordinary placement.
  `llama_model_get_bicore_memory_placement_v2` copies the model's placement
  decision, including the requested policy, actual PLE placement, any fallback
  reason and separate byte counts for PLE and resident token embeddings.
  The snapshot lock protects only publication and reading of the record.
  Device work runs outside the snapshot lock.
- **Coupling.** At upstream `78ab1ed222410777bc1431254de47f2fae04428f`,
  this patch extends the by-value `llama_model_params` and its default
  initializer. The compiler describes the public record layouts separately for
  each target. Recheck the model lifetime and the placement hooks on pin updates.
- **Alternative and removal.** Retain the normal loader when no placement
  preference or outcome is needed. Remove the extension when the upstream
  loader exposes an equivalent policy argument and placement report.

## Qwen4 speed-priority PLE placement

- **Scope.** `qwen4exp-report-file-backed-rows.patch` reports the ordinary
  file-backed placement when present. On the existing optimized Wasm64 JSPI
  path, `llama-qwen4-resident-ple.patch` shares one immutable upload across
  contexts of a speed-priority model. The owned WebGPU source gathers packed
  width-128 Q5_0, Q8_0, and IQ4_NL rows directly, preserving their original
  bit patterns until evaluation. With a compatible host Q4_K, Q8_0, or BF16 token
  embedding, the existing lookup gathers both tables from the same shards.
  This variant replaces the writable row cache with reads of the model's
  original packed rows.
- **Limits and fallback.** The combined upload is capped at 24 GiB per model
  across at most six model storage bindings. The token embedding fits only
  when it can be appended to the final shard within the device's binding
  limit. Each read stages at most 4 MiB and the queue drains every 64 MiB or
  less. PLE-only residency and the file-backed path remain available for
  other device limits and model geometries. Only a complete upload that its
  context can bind is published. Cancellation leaves the model eligible to
  retry.
- **Coupling and removal.** This depends on the file-backed reader, the exact
  row-directory provider and the native model lifetime. Recheck the row
  encoding, device identity, and checked WebGPU allocation at each pin change.
  Remove it when an upstream provider supports equivalent packed row placement
  and direct gathers.

## Indexed IQ3_S down projection on Apple WebGPU

- **Scope.** `ggml-webgpu-indexed-iq3s-down-wg128.patch` uses a 128-invocation
  workgroup for the existing IQ3_S K512/M2048/E256, eight-route, single-token
  projection on fixed-SG32 Apple adapters. It keeps four output rows per
  workgroup, the existing binding layout and dispatch grid. Admission shares
  the physical range checks of the indexed Q8 down path. Split weights,
  incompatible shapes, overlaps, and explicit precision or scales keep the
  existing routing.
- **Validation.** On physical Apple WebGPU the two full IQ3_S expert banks
  matched bit-for-bit with WG256, including guard, masked, and nonfinite cases.
  Both timing orders showed a speedup for the isolated projection. This test
  does not measure whole-model throughput.
- **Coupling and removal.** Recheck the legacy IQ3_S dot's participating lanes
  and reduction, the four-row tile selection, and the shader cache key on
  upstream updates. Remove this patch when the upstream factory selects an
  equivalent variant.

## Indexed IQ3_S gate, up and SwiGLU on Apple WebGPU

- **Patch and source.** `ggml-webgpu-indexed-iq3s-swiglu.patch` against
  llama.cpp `78ab1ed222410777bc1431254de47f2fae04428f` with the owned
  `native/webgpu/indexed_iq3s_swiglu.wgsl` embedded by the standard tooling.
- **Scope.** A single-token broadcast F32 activation, shared top-eight input
  to two IQ3_S 2,048 × 512 × 256 banks, and a split F32 SwiGLU, on Apple
  WebGPU reporting fixed subgroup width 32. The ordinary projections must
  qualify for the same independent SG32 path. The fusion keeps the two
  packed weight views and their offsets, uses the original expert IDs, and
  writes only the final output. It introduces no additional weight storage.
- **Safety.** Check the full storage spans and their owning device, including
  the binding prefix of each bank and the eight-ID view within its wider sort
  tensor. Same-buffer ranges may be disjoint. Overlap, split weights, another
  consumer of an intermediate, and an unsupported or rejected optional
  pipeline retain the ordinary sequence. Recheck the graph, including
  newly attached intermediate readers, after a cold pipeline attempt.
- **Validation and removal.** Native normal and profile tests check actual
  dispatches, bank offsets, optional failure and graph mutation. The
  dedicated shader preserves the packed IQ3_S lane arithmetic, its fixed
  quantization codebook and the subgroup reduction order. Recheck them against
  the ordinary independent IQ3_S shader on upstream updates. Production
  performance must be measured on physical WebGPU. Remove when upstream
  can combine the same graph with equivalent coverage and fallback.

## WebGPU allocation snapshot

- **Scope.** The synchronous `bicore_llama_get_webgpu_memory_v1` wrapper reads
  existing allocation metadata on an idle, live model and context. The
  implementation lives in a separate owned C++ translation unit.
- **Coupling.** At upstream `07ba74babd586c6b5f558d196e3cf7cc1eea26f4`, the
  wrapper reads the staging breakdown API, the model's owned buffer breakdown,
  and the exact ordinary/iSWA KV cache types. Recheck the buffer and state
  accounting on each pin update. Wasm32 returns unavailable because upstream
  totals may overflow before conversion to 64 bits.
- **Public API alternative.** Omit native allocation figures until upstream
  exposes an equivalent stable query.
- **Validation.** The generated ABI and linked Wasm64 browser profile were
  checked with a synthetic CPU model under Node. This covers layout, the
  synchronous export, and the absence of a new adapter acquisition during the
  query. Physical WebGPU allocation measurements and inference performance
  remain unverified.
- **Removal.** Replace the private reads when a stable upstream API reports
  the owned allocation breakdown with checked widths.

## Context initialization progress

- **Scope.** `llama-context-initialization-progress.patch` reports entry into
  the initial output, model memory and scheduler reservations. The optional
  thread-local observer also receives completed byte counts from the owned
  Qwen4 WebGPU provider when uploading resident per-layer and token embeddings.
  Each attempt uses its own total. The provider reuses the existing checked
  queue drains, including in builds without profiling.
- **Alternative.** Upstream weight progress ends before context creation.
  Callers can simply indicate activity until initialization returns if they
  have no need for individual stages.
- **Coupling.** At llama.cpp `79513e8fbb9d1d668b5d5f085789576aa077b061`,
  recheck constructor order, the shared context-progress header in prepared
  sources, serialized callback lifetime across suspension and Qwen4 upload
  window acceptance, fallback and cancellation. The callback is synchronous.
  The return from context creation determines success.
- **Validation.** The native `weight-plan` fixture checks stage ordering and
  observer removal with a synthetic CPU model. ABI tests check the synchronous
  export and unsigned 64-bit counters. WebGPU device timing, physical transfer
  and throughput require separate validation.
- **Removal.** Retire the constructor hooks, observer and related bindings
  when upstream exposes equivalent initialization and upload progress.

## Weight allocation plan and host buffer accounting

- **Scope.** `llama-weight-allocation-plan.patch` adds an opt-in synchronous
  callback to `llama_model_params`. The non-mapped loader reports the selected
  WebGPU and host weight buffer sizes after placement and before checked or
  ordinary allocation. Declining follows the loader's existing cancellation
  path. The caller can free resources after the call returns and start a new
  attempt. The core owns no eviction policy. The separate host query in
  `native/abi/webgpu-memory.cpp` measures live host-backed GGML buffers.
- **Alternative.** Without the patch a caller can defer decisions until the
  model is loaded. Ordinary load progress starts after weight allocation.
  File size includes tensors that may be read lazily and gives no placement.
- **Coupling.** At `79513e8fbb9d1d668b5d5f085789576aa077b061`, recheck
  the parameter layout and defaults, the ordering in `load_tensors`,
  `ctx_map` lazy flags, GGML buffer packing, the WebGPU registry name,
  and the private model and context breakdowns on each update. The callback
  adds a tensor metadata traversal when enabled. A new attempt repeats
  metadata processing and can choose a different placement. The plan
  excludes mapped loads, fitting passes, lazy ranges, state and scratch.
  Backend size calculations use `size_t`. Device totals on Wasm32 may be
  incomplete. Host buffers must fit in linear memory.
- **Validation.** The `weight-plan` native contract uses a synthetic CPU
  GGUF to check cancellation before progress, retry, agreement with the
  allocated weight size, context growth and dry runs. The file-backed rows
  fixture also checks that the reported and allocated bytes both decrease
  for lazy Qwen4Exp tables, including split GGUF inputs. The current ABI tests
  cover the callback and synchronous getter on both pointer widths.
  Physical WebGPU residency and load latency require separate measurement.
- **Removal.** Replace the hook and private reads when upstream provides
  equivalent pre-allocation notification and live per-backend accounting,
  or remove them with their callers if those capabilities are dropped.

## Fresh decoder sequence removal

- **Scope.** `native/abi/sequence-removal.cpp` exports the ordinary
  `bicore_llama_sequence_removal_v1` query on all profiles. The caller owns
  an unwritten context. The query predicts the result of removing the last
  of two successfully decoded tokens, without allocating a batch or running
  the model. A caller that cannot establish freshness must skip the query.
  The public API alternative is to run the two-token probe and clear its data.
- **Coupling.** At `79513e8fbb9d1d668b5d5f085789576aa077b061`, exact KV
  and iSWA caches accept the edit. Exact hybrid and indexed hybrid caches
  consult the recurrent module first. A retained state tensor and zero
  rollback slots preclude this edit. Other types, rollback configurations
  and ambiguous cases return unknown. The answer describes the memory
  operation only. It cannot establish prior use, buffer contents or whether
  inference will fit. Recheck type identities, layer filtering, rollback
  semantics and zero initialization in `llama_memory_bufs::emplace` on updates.
- **Validation.** The CPU `sequence-removal` test uses upstream synthetic
  models to compare the two-token probe and a fresh metadata-only reset
  followed by synchronization, including output logits, serialized state
  and restored-prefix continuation. The generated ABI test checks the
  normal export, constants and context pointer width. These checks do
  not establish physical WebGPU performance.
- **Removal.** Replace this private classification when a public upstream
  capability query covers the same operation.

## Current preparation contract

The production recipe is `runtimes/llama-cpp/tools/recipe.ts`, executed by
`tools/prepare.ts` in this runtime. It applies individual reviewable patches to a
private coherent source tree and then runs the unchanged upstream shader emitter.
Input/output digests identify the selected inputs and results; they are not
whole-file compatibility gates. C++ compilation and focused native/behavioral
checks establish separate contracts. See
[the source-preparation contract](../../../docs/source-preparation.md).

The entries below describe each retained change's supported behavior, coupling,
limits and removal condition. Current compilation uses the final composition,
not a chain of historical generated-header fixtures. Historical numerical
comparisons, when retained by tests, own their reference inputs separately.

## Four-value staging for the long Q6_K prefill projection

- **Scope.** `ggml-webgpu-q6-prefill-shared-k4.patch` selects four-value
  F16 workgroup staging for the existing paired-half M64/N32/K32 tile on
  contiguous ordinary Q6_K K19968/M6656 projections with 32–128 input
  columns. It retains ascending-K F32 accumulation and the original
  activation tail masks. Explicit precision or scaling overrides, aliased
  bindings, row-strided layouts and other geometries retain their previous
  selection.
- **Coupling.** The provider cache key distinguishes the staging layouts.
  Both variants use 64 invocations and 6144 bytes of workgroup memory. Weight
  storage, parameter and bind-group layouts, dispatch count, and device-wide
  allocation stay the same. The shader needs `shader-f16` and uses no
  subgroup instructions. Recheck the Q6_K decoder and the shared-tile
  template at the next upstream pin update.
- **Validation.** The bounded Apple WebGPU comparison used the complete
  K19968/M6656 tensor and full output grid for 37 and 98 columns, with
  deterministic activations. All outputs matched bit-for-bit. This was a
  dispatch comparison, with runtime prefill and other adapters subject to
  separate measurements.
- **Removal.** Retire the overlay when the upstream WebGPU provider offers
  equivalent workgroup staging or supersedes this tile for the same shapes.

## Guarded four-value staging for Apple Q6_K prefill

- **Scope.** `ggml-webgpu-q6-prefill-guarded-k4.patch` extends the existing
  Q6_K prefill staging to contiguous ordinary K6144/M2560 projections at 39
  and 90 columns, and K2560/M10240 at 128 columns on Apple WebGPU. The
  M64/N32/K32 tile reads live activation columns and zero-fills its tail.
  Explicit precision or scale, aliasing, packed storage, and incompatible
  shapes or device limits retain their previous dispatch. The K6144/M2560
  projection at 128 columns keeps the independently selected N64 tile.
- **Coupling.** The guarded tile shares the workgroup memory size of the
  existing Q6_K tile and uses the same bindings, activation conversion and
  ordered F32 accumulation. Its shader cache entry is distinct from the
  existing scalar-load K4 tile. Recheck the complete K tile and column guard
  when updating the upstream shader factory.
- **Alternative and removal.** Keep the generic paired tile for these shapes
  or retire this patch when upstream dispatches equivalent staging.

## Prepared Qwen4 WebGPU decode

- `qwen4exp-webgpu-t1-request.patch` gives the WebGPU backend an explicit
  allocation-scoped request for single-token, single-sequence Qwen4 text
  decode with a logits output and no graph sampler. The scheduler attaches it
  after normal input copies to a whole split and renews it after allocation or
  an intervening generic execution. Model admission follows the Qwen4 option.
- `ggml-webgpu-qwen4-t1-plan.patch` prepares dispatches for that request
  in the provider. The backend context owns the plan and keeps its bound
  pipeline, bind group, and parameter packets while the allocation, device,
  buffer generation, and relevant encoder configuration match. Token, position,
  and recurrent or KV data continue to arrive through the original inputs.
  `ggml-webgpu-qwen4-t1-indirect.patch` retains the argument buffer and byte
  offset of indexed indirect dispatches. Each replay runs their classifier
  first and lets WebGPU read the current dispatch arguments. Other unsupported
  commands keep the ordinary encoder.
  Normal Wasm64 JSPI builds use the pinned Emdawn handle accessor to register
  the plan's pipelines and bind groups in JavaScript and encode one batch per
  call. The plan releases those references on invalidation. Registration can
  fall back to native replay before any dispatch. On a synchronous encode
  failure, abandon the current encoder and use native replay for the
  remaining batches after checking device health. Earlier submits remain
  committed to their positions in the queue.
  On marked single-token splits, HC POST/RMS can reuse the block input range
  for its normalized output after the workgroup has finished all block reads.
  The GPU profile retains its timestamped passes.
- `ggml-webgpu-qwen4-shared-expert-hc.patch` merges the shared-expert tail and
  HC update on marked splits when their shared result has no other consumer.
  It preserves both HC outputs and the RMS reduction order. The original
  dispatches remain available when binding, closure, or pipeline checks fail.
- **Coupling.** At upstream `78ab1ed222`, scheduler allocation, the llama
  graph's input update contract, the WebGPU arena, and the native observation
  fixtures establish this boundary. Recheck the model's graph reuse and input
  setters, device and buffer invalidation, and any new encoder operation that
  issues work outside the recorded dispatch builder on upstream updates.
- **Alternative.** The model option can use the ordinary graph encoder on the
  same device. No additional Wasm profile or public application export is needed.
- **Removal.** Remove the request and provider plan together once equivalent
  prepared WebGPU execution is available upstream.

## Qwen4 compact sampling readback

- **Scope.** `llama_decode_bicore_with_sampler` accepts a borrowed sampler hint
  and returns the ordinary decode status. Normal WebGPU Wasm64 builds can
  capture the upper 40 logits for an eligible Qwen4 text-token decode. All
  profiles expose the function. The ordinary decode supplies the full row
  whenever the optimized model, sampler, output shape, or provider is
  unavailable. The later sample applies and accepts the original chain once.
- **Coupling.** At llama.cpp `78ab1ed222410777bc1431254de47f2fae04428f`,
  this uses the existing logical T1 admission and the current scheduler graph.
  The provider preserves a raw snapshot in the same submission as the
  generation-tagged candidate packet. Late raw reads have a separate receipt.
  Active grammar, penalties, ambiguous ranks and nonfinite logits use the full
  row. Writable logits access also invalidates the compact view.
- **Validation.** Verify a compiled ABI in both the optimized and ordinary
  source modes. Verify raw bytes, sampler ordering, seeded repeat sampling,
  stale submissions and backend completion in Wasm. Device throughput and
  first-token timing require physical GPU measurements.
- **Removal.** The existing full-row decode and sampler remain usable while
  upstream has no equivalent exact top-candidate output. Remove the extension
  and its provider together when upstream exposes an equivalent result.

## Qwen4 guarded follow-on decode

- **Scope.** An eligible Qwen4 text context may opt in with
  `llama_context_params.bicore_qwen4_pair`. Normal WebGPU Wasm64 JSPI can
  use cached embedding and PLE rows to evaluate a follow-on on the same
  queue as the base token. The public decode returns a ticket only for a
  transaction the caller must retire. Other profiles return the ordinary
  decode result with an empty ticket. `llama_finish_bicore_qwen4_pair_and_continue`
  can return another held evaluation after a commit when the same supported
  greedy or compact-compatible sampler and the next input rows are available.
  All source profiles declare the same function. Unsupported profiles clear
  the output ticket and return `-3`.
- **Deferred row setup.** At pin `79513e8f`, reserving the recurrent and
  rollback storage when creating a context is necessary to enable a later
  pair or window. Uploading an entire speed-priority PLE table and token
  embedding at that point can waste work for callers that only decode
  ordinary tokens. With pair reservation enabled, the optional trailing
  `bicore_qwen4_defer_rows` flag postpones that upload and row configuration
  on the speed-priority path. Leaving the flag false preserves eager setup.
  The trailing field keeps existing offsets but increases the size of
  `llama_context_params`. Always use matching headers, schema and runtime.
  `llama-bicore-sampling-decode-api.patch` exposes the same interface on
  every profile. Implementations without the guarded provider return
  `UNAVAILABLE`.
- **First use.** Query `llama_bicore_qwen4_prepare_rows_v1` with a null
  sampler to distinguish a deferred directory from an unavailable or ready
  one. On first use, pass a supported greedy or compact sampler before
  querying window capacity or drawing a token. The call synchronizes the
  context and may suspend. It borrows the sampler without advancing it.
  Honor `BUSY` for outstanding selections and transactions. On cancellation
  stop the request and query again before retrying. If a second context
  is cancelled while binding already resident weights, keep its directory
  deferred so it can retry without another upload. Discard the context on
  failure. A ready directory can use the file-backed fallback after a
  rejected allocation. Inspect model memory placement separately. The
  provider reuses published weights only on a compatible device and epoch.
- **Ownership.** `llama_sampler_sample` applies and accepts the real host
  sampler once. A native sample record binds the first output generation,
  sampler, row and ID to the ticket. The follow-on is committed only after
  the caller continues with that token. Rejection, cancellation and
  invalid output receipts restore any touched base K/V rows and keep the
  recurrent and QSA state of the accepted prefix.
- **Implementation.** `llama-qwen4-guarded-pair.patch` connects the
  scheduler, transaction state and model graph at upstream `78ab1ed222`.
  The owned provider sources under `native/qwen4-pair/` hold the row
  directory, undo buffers and independent outputs. A valid terminal
  transfer supplies greedy results or ordered top candidates for both
  evaluations. Write suppression also prevents ranking the second output
  on an input-row miss. Two unsuccessful proposals switch to ordinary
  decodes so the row cache can warm without repeatedly scheduling a
  follow-on. Repeated failures increase the interval from 4 to 8 and then
  16 tokens. A committed proposal restores the initial interval.
  `llama-qwen4-guarded-continue.patch` connects repeated guarded
  evaluations to the existing output and rollback owners. The provider keeps
  file-backed width-128 Q5_0 PLE rows in their original representation and
  expands them during the device lookup. Its cache holds at most 65,536 rows
  within a 16 MiB allocation budget. Unselected formats retain the F32 cache.
  The sampler-aware single decode also uses the existing exact greedy selector
  for host greedy samplers, including the nested chat chain when a lazy grammar
  is detached or awaiting its trigger. The original sampler receives the token
  acceptance. Active grammar uses the regular logits and grammar path.
- **Validation.** Verify the fallback signatures in ordinary profiles and
  both transaction outcomes against sequential decode. Include wrong
  samples, cancellation, stale commands, raw logits, and the same seeded
  sampler sequence. For deferred rows check zero initial uploads, recovery
  from cancellation, rejected allocations, shared model ownership and a
  return to single-token decode after settling a window. Timing and the
  proposal acceptance rate depend on the device and input.
- **Graph input view.** `llama-qwen4-guarded-suffix-view.patch` supplies
  up to two later graph inputs over the clean single-sequence prefix. The
  views share live KV and the first reserved recurrent destination. The first
  owner preallocates the append nodes and QSA capacity before queue submission.
  It publishes the accepted prefix only when the transaction certifies that the
  retained state has that exact length.
- **Removal.** Remove the provider and transaction hooks together when
  upstream has a same-queue mechanism with equivalent state and sampler
  guarantees. A caller may leave the context option disabled.

## Qwen4 multi-token decode windows

- **Scope.** The optional decode window can follow up to three tokens with
  cached embedding and PLE rows in an eligible Qwen4 context.
  Normal WebGPU Wasm64 JSPI uses one terminal readback for the base and
  guarded evaluations. All profiles declare the same entry points through
  `llama-bicore-qwen4-window-api.patch`. An unavailable window reports zero
  capacity and the caller can use ordinary or guarded-pair decode.
- **Stock sampling.** `llama-bicore-qwen4-ranked-window-api.patch` provides
  separate ranked decode, capacity and sample calls. The private ranked-window
  host and context patches restrict use to the supported stock sampler chain
  and preview its draws without advancing the live sampler. The GPU uses
  compact top-40 rows and the preview to propose input IDs on the same queue.
  The caller uses the stock CPU sampler to confirm one output at a time and
  only settles the matching evaluated prefix. The terminal readback carries
  both the independently authenticated base and the compact ranked rows.
- **Graph and queue.** At upstream `78ab1ed222`,
  `ggml-qwen4-sealed-scheduler.patch` freezes the backend split and mutable
  host inputs for each position over one reserved arena.
  `ggml-qwen4-compact-frozen-splits.patch` admits one producer and one split
  and bounds its metadata by the supported copy inputs.
  `ggml-webgpu-qwen4-record-stage.patch` counts the actual guarded batches
  before submission. `ggml-webgpu-qwen4-sealed-packet.patch` finalizes each
  stage's command buffers before the checkpoint. The stage holds its uniforms
  and submits its buffers once after row selection and host input upload.
  Optional shader readiness is checked when sealing. Submission checks the
  identity and lifetime of the resources referenced by the sealed commands.
  Wasm64 JSPI uses the existing Emdawn bulk encoder for consecutive launches
  in each guarded compute pass. It preserves live-grid gates and the batch
  completion copy. A partial encoder is discarded and the same batch is
  recorded again before any queue submission.
  `llama-qwen4-sealed-window-context.patch` supplies position-specific inputs
  and physical undo ranges.
  Retired windows reuse device pipelines and bounded control buffers.
  `ggml-webgpu-qwen4-guarded-bind-groups.patch` reuses bind groups whose
  pipeline and complete buffer bindings match. Its guarded cache is bounded
  to 4,096 entries and is invalidated when buffers or the uniform arena
  change. It can borrow an exact match from the ordinary positional cache
  without advancing or replacing its entries. `ggml-webgpu-qwen4-recorded-coverage.patch`
  checks that the plan accounts for the full graph and its encoded launches.
  Metadata-only spans need no launch. A missing compute span declines the
  recording before the parent state changes.
- **Settlement.** `llama-qwen4-context-window.patch` and
  `ggml-webgpu-qwen4-window-provider.patch` verify the terminal transaction,
  backed-up rows, stage completions and candidate sequence. Keep the last
  evaluated row in isolated storage before a stopped successor uploads its
  frozen inputs. An authenticated capture enables direct publication of the
  entire evaluated prefix. Accepting fewer stages restores the authenticated
  backup and runs ordinary decode on only the accepted IDs. This fallback
  also handles a missing early capture. The backup includes the GPU finite-KV
  proof words for tracked rows. Restoration preserves any intervening host
  invalidation. Keep the backup live until CPU
  publication completes, so cancellation can still restore it.
  Raw logits have a separate stamp tied to the isolated row copy. If the
  transaction cannot prove safe retirement the context must be discarded.
- **Validation and removal.** Verify real profile declarations, warmed
  successive windows, missing rows, partial settlement, stale or dropped
  commands, sampler accept counts and raw logits against ordinary decode.
  Physical throughput depends on row reuse, graph preparation and the device.
  Remove the provider, sealed graph and public hooks together when upstream
  offers equivalent device selection, rollback and sampler guarantees.

## Qwen4 BF16 hyper-connection weights

When Qwen4 optimization is enabled, `qwen4exp-bf16-hc-projections.patch`
can select a private layout for the loaded BF16 8192-by-260 merged HC
down/inject matrices. The provider checks WebGPU placement, storage limits
and subgroup capability at load time. Devices that can select the
subgroup-matrix reader, CPU placements and explicit overrides use the
ordinary layout.

`ggml-webgpu-qwen4-hc-buffer.patch` interleaves equal 32-bit BF16 pairs from
four rows. The allocation and original BF16 values keep their size.
Each packing band uses 64 KiB of temporary storage. Partial transfers and
copies across buffer types use logical GGML bytes.
`llama-model-loader-webgpu-private-upload.patch` retrieves the transfer
alignment from the provider and shares the loader's staging, queue and
cancellation rules between the HC layout and paired Q6_K.

`ggml-webgpu-qwen4-hc-storage.patch` records the layout in dense pipeline
keys. Paired single-token shaders read the four rows together. Scalar,
packed, and unfused readers also understand the layout and keep their
arithmetic order. Recheck the model's weight consumers, transfer entry
points and placement constraints on upstream updates. Remove the
overlays and owned headers once equivalent layout and transfer support
is available upstream.

### HC projection tiles and GPU Profile comparison

`ggml-webgpu-hc-k8192-r4-template.patch` extends the existing BF16
matvec template before shader embedding in both modes.
`ggml-webgpu-hc-k8192-r4.patch` chooses the four-row tile for one-column
fused HC projections with interleaved BF16 weights on Apple fixed SG32.
It keeps the same per-row accumulation order and output layout.
The native recorder checks the 65-workgroup dispatch and the retained
eight-row tile on other vendors. An Apple WebGPU comparison with 80
real BF16 projections measured about 4.65 ms for R8 and 1.70 ms for R4.
R4 outputs were bitwise equal in six checks across two weights.

The GPU Profile-only
`ggml-webgpu-hc-occupancy-profile.patch` compares the full scale/SiLU
projection for named 8192-by-260 single-token HC down/inject weights. The
BF16 path requires the four-row interleaved layout and fixed subgroup width
32. The Q8_0 path uses the actual quantized layout and fixed width 16 or 32.

The probe times passes of 16, 32, 64, or 128 identical dispatches in A/A,
ABBA and BAAB order after untimed warm-up. It compares one warm-cache weight
and attention and FFN weights at layers 1, 19 and 39. All trial outputs stay
in a 2064-byte context scratch buffer. The kernel-timing schedule uses
BF16 R8 or Q8_0 R4 for the graph write to preserve the comparison baseline.
Production-scheduled profiling uses the same selection as ordinary
execution. The first observed baseline pass for
each weight is labelled separately so the consumer can report coverage.
A later graph measures both variants separately for each of the 80 production
weights, with one bounded 128-dispatch interval per variant. The order
alternates across each weight family. Pair coverage distinguishes missing
weights and short timestamp intervals from a complete comparison.
A rejected pipeline or exhausted parameter/query budget leaves the
production operation unchanged.

Revalidate consumers and bindings after optional pipeline creation.
Provider tests cover grouping, pass order, uniforms, scratch ownership,
and fallback. This diagnostic does not change the ordinary tile selector.
Remove both overlays when upstream provides an equivalent comparison.

## WebGPU recurrent state updates

- `ggml-webgpu-gdn-cache-inplace.patch` applies to llama.cpp b12973. For one
  sequence, one token, one snapshot and a scalar gate without pending replay,
  Gated Delta Net can update the exact F32 recurrent cache cell through a
  single writable binding. The recurrence and state layout are unchanged.
- Both this path and the existing disjoint-cache fusion require an active copy
  and a private snapshot. The matcher uses the graph's original use counts
  alongside its current views because the scheduler can replace an operand
  while retaining a transfer from the original tensor. Recheck the snapshot
  layout, per-invocation state ownership and scheduler bookkeeping on pin updates.
- The existing two-dispatch path remains available. Native provider tests
  exercise both fusions, inactive copies and snapshot readers, including
  readers on another backend. The prepared shader is included in the canonical
  embed. Remove the patch when upstream provides equivalent writes and
  preserves the same graph observations.

- `ggml-webgpu-gdn-t1-state-reload.patch` extends that in-place path against
  llama.cpp `78ab1ed`. For 32 heads of width 128, each invocation reads its
  own cache row for the first dot product, then reads and updates its entries
  during the second. This removes the thread-local state array and a trailing
  barrier while keeping the reduction order, persistent storage, ownership,
  uniforms and dispatch grid. It can read more bytes from device storage if
  the second pass misses cache. Other configurations keep the existing shader.
  Verify the in-place admission and replay the emitted shader against the
  ordinary recurrence. Remove when the upstream path has an equivalent
  single-token schedule.

- `ggml-webgpu-gdn-t1-state-vec4.patch` groups the cache loads and stores of the
  same one-token recurrence into four F32 values at a time. It requires a
  16-byte-aligned cache binding offset, bound size and live prefix. The update
  loop advances one element at a time as in scalar reload, loading and storing
  the cache in four-element groups. The grid, cache format and bindings stay
  the same. The existing scalar reload remains available for other
  layouts and is the no-patch alternative. The native provider tests exercise
  aligned and unaligned bindings, and the emitted shaders can be replayed with
  successive state updates. Remove the overlay when the upstream schedule
  provides equivalent aligned accesses and preserves the recurrence results.

## WebGPU decay gate

- **Patch** `ggml-webgpu-add-softplus-mul.patch` combines a short F32 row's
  addition, softplus and multiplication in one dispatch. The shader uses the
  existing softplus approximation and preserves the operation order.
- **Admission** Require one row, checked storage ranges, active operations and
  exclusive consumers of both intermediates. Exact source reuse is permitted
  when the result replaces the same row. After scoped pipeline initialization
  the encoder checks the current graph and binding ranges again.
- **Validation and removal** The provider tests cover allocated graph
  intermediates, optional pipeline rejection, and observers. The canonical
  embed uses the patched unary shader. Remove when upstream implements an
  equivalent checked fusion.

## Qwen4 WebGPU attention gate

`qwen4exp-strided-attention-gate.patch` adds a model parameter bit for Qwen4
optimizations and a synchronous model-level eligibility query. The bit is off
by default. Upstream now reads sigmoid inputs directly from the strided
gate view of the Q projection. The opt-in limits the additional fusion to
eligible single-token decode graphs. The MTP graph keeps upstream behavior.

`qwen4exp-attention-gate-fusion-hint.patch` marks the WebGPU subgraph for
`ggml-webgpu-qwen4-attention-gate-fusion.patch` for 256 values across each of
16 heads. The encoder combines sigmoid and multiplication in one dispatch
when both intermediates are private and one checked F32 storage binding
covers the gate, attention and result. It
retains the sigmoid approximation and its F32 rounding before multiplication.
The graph keeps the original view live through the multiply so the allocator
cannot reuse the gate storage as output while the fused shader is reading it.
Unsupported layouts and unavailable pipelines continue through the separate
operations. The provider tests cover the matched graph, exact in-place output,
and fallback on unsafe aliasing, live consumers and pipeline rejection.

At graph construction the route requires a single sequence, a normal graph,
a WebGPU layer with device-local Q-projection weights, an F32 projection, KV
offload, and no evaluation callback or active LoRA. GPU profiling can still
count the dispatches in its dedicated artifact. Model eligibility does not
imply that a particular prefill or decode used the route. The same option and
bindings are present in CPU builds, where eligibility is zero.

Remove the graph hint and fusion when upstream eliminates the sigmoid
intermediate with equivalent arithmetic and alias checks. Keep the parameter only while another architecture
optimization needs it.

## WebGPU paired Q6_K projection weights

The Qwen4 optimization flag can select a private WebGPU buffer type for the
independent Q6_K 2,048-by-248,320 GGUF output matrix and the Q6_K
2,048-by-12,288 merged recurrent input matrices. The loader retains normal
placement checks and explicit overrides. Two 210-byte Q6_K blocks fit in the
same 420 bytes with both 208-byte payloads aligned to u32 and their two
multipliers adjacent. The buffer exposes standard Q6_K bytes to callers and
translates uploads, readback, and copies in bounded bands. Its physical
layout is part of the dense WebGPU pipeline keys. Supported dense paths
share this allocation across token generation and multiple output rows.
On fixed-width subgroup 32 devices, the single-token vocabulary projection
shares each activation load across eight independent output rows. The recurrent
projection uses four rows on Apple and eight on other fixed-width subgroup 32
devices. The Apple comparison covered all 14 eligible Q6_K recurrent matrices in an official
Qwen4 Q4_K_M file. Both comparison orders were 1.07–1.11× faster for four rows,
with bit-identical outputs under finite and wide inputs.
The merged recurrent projections can reuse the packed weights across two
to four activation columns on fixed-width subgroup 16 and 32 devices.
Each column retains the corresponding single-token dot and reduction order.
Misaligned activations, non-contiguous activation rows, overlapping bindings,
and explicit scaling or precision keep their ordinary kernel selection.
The loader recognizes this private type through the provider's upload
alignment hook. File reads and mapped sources upload complete block pairs in chunks
and reserve space in the existing loader queue budget before submitting.

The upstream provider assumes one physical layout per quantized tensor
type. This overlay connects the opt-in loader selection, device buffers and
the Q6_K shader loads while preserving the existing quantized values and
accumulation order. The regular WebGPU buffer remains the alternative for
other placements or an unavailable private type. Remove the overlay when
upstream can select and consume the equivalent layout with bounded upload
and readback.

## WebGPU shared-expert output

`ggml-webgpu-shared-expert-tail.patch` combines the scalar sigmoid gate, the
shared expert's F32 multiply, and the routed output's add. It targets contiguous
2,048-element single-token outputs with both projections already available.
One storage binding covers the scheduler-provided arena. Exact routed/output
reuse and private in-place intermediates are permitted. The encoder checks
physical ranges and the current readers, including after a cold pipeline wait.
The preparation step copies the owned encoder and shader from `native/webgpu/`
before applying the WebGPU patches. The patch connects them to the upstream
provider and shader library.
The shader transfers the rounded product between workgroup lanes before adding
it to the routed output. Graphs with other layouts, observed intermediates, or
rejected pipelines use the existing three dispatches.

The native provider checks the selected ranges, fallback and cold readers.
Numerical replay compares emitted shaders against the separate operations.
Retire this overlay when upstream fuses the same graph and preserves the
rounding and binding behavior.

## WebGPU GDN beta/alpha projection

`ggml-webgpu-gdn-projection.patch` combines the single-token BF16 2,048-by-64
projection with its two 32-row coefficient outputs. It preserves the existing
256-invocation subgroup matvec and F32 accumulation on fixed SG16 or SG32
devices. Beta uses the existing sigmoid expression. Alpha uses the bias,
softplus and multiplier in the existing order, with a shared WGSL `log1p`
implementation. Each output has its own checked storage binding, disjoint from
the other bindings. The planner rechecks the active graph after scoped
compilation and falls back to the existing dispatches for observed
intermediates, unsupported storage, or optional pipeline rejection.

The native contract covers graph closure, bindings, device limits and cold
pipeline revalidation. The original matvec, sigmoid and decay gate remain the
alternative. Remove the overlay when upstream provides equivalent fusion
without changing the coefficient arithmetic or the stock reduction.

`ggml-webgpu-qwen4-gdn-four-columns-template.patch` and
`ggml-webgpu-qwen4-gdn-four-columns.patch` also admit the marked four-token
Qwen4 verification graph. The kernel retains the single-column workgroup and
coefficient arithmetic, reduces the four columns together using 16 KiB of
workgroup storage, and writes each column to both existing output bindings.
It checks the four-column view strides and uses a separate live-reader index
for the discarded intermediates, including after cold pipeline creation.
The broader activation and output shape is private to the marked graph.

## Compact CPU expert routes

- `ggml-cpu-moe-compact-routes.patch` changes the CPU `MUL_MAT_ID` scratch
  layout at `7dca4a8daa01d1c040332dddd2cd236eab494e86`. Multi-token graphs
  with at least three experts and a nonempty selection reserve mappings in
  proportion to the number of routes. The one-token and small expert paths
  keep the fixed-width table.
- The planner and worker share a layout calculation. Thread zero counts routes
  and stages valid IDs in one walk, then scatters them in reverse to preserve
  their original order within each expert. The existing barrier publishes the
  table. Recheck scratch alignment, the tiled kernel's mapping layout, and the
  Wasm indexed Q2 reader whenever the CPU operator changes.
- Apply before `ggml-wasm-indexed-q2-multicol.patch`, which uses the same
  per-expert spans. Quantization, masks, broadcast, scales, and `use_ref`
  behavior are preserved.
- Masked slots are cleared using the destination element stride. The Wasm Q2
  specializations that store floats require an F32 result. BF16 results use
  the upstream compute kernel with the same routing table.
- Native contract tests check the plan's scratch bound, reuse, and numerical
  results with padded, repeated and masked IDs for F32 and BF16 outputs. A synthetic Flash Next T128
  CPU operation used 933,056 bytes of one-thread scratch versus 6,150,336 with
  the old table. The saved workspace is per graph, shared across layers.
  End-to-end browser latency and peak process memory are separate measurements.
- The alternative is to retain the upstream fixed-width table. Remove this
  patch when upstream has bounded expert routing scratch and adapt the Wasm
  reader to the resulting layout.

## Paired quantized tiles for short prefill

- `ggml-webgpu-quant-short-prefill.patch` extends the existing paired Q2_0 and
  Q8_0 WebGPU matrix kernels against `7dca4a8daa01d1c040332dddd2cd236eab494e86`.
- Use eight input columns per workgroup for measured five-to-eight-column
  projections and sixteen for eligible Q8_0 projections with nine to sixteen
  columns. Their shared tiles keep complete K blocks and guard activation loads
  for the unused columns. Eligible larger partial Q8_0 tiles reuse the existing
  32-column guarded staging. Quantized weights and F32 accumulation order stay
  the same. The tiles require no additional GPU buffers.
- The Q8_0 projection with K10240 and M320 retains the 32-row tile at five to
  eight columns to keep its ten independent workgroups. The eight-column
  variant uses 2,560 bytes of workgroup memory. For 33 to 48 columns, two
  24-column tiles per row group retain the twenty workgroups and reduce unused
  columns. This variant uses 3,584 bytes of workgroup memory.
- Apply after the paired-weight and partial-column staging overlays. Admission
  checks the observed K/M layouts, input and output types, batch layout, and
  device limits. The matrix cache distinguishes the column counts and reuses
  each shader when the number of valid columns varies inside its tile.
- Native provider contracts cover cache reuse, dispatch geometry, bindings and
  fallback boundaries. Software WebGPU comparisons validate output and kernel
  duration for representative shapes. Browser inference timing is separate.
- The equivalent upstream matrix pipeline remains the general fallback. Remove
  this layer when upstream supplies the same behavior or the paired kernels are
  retired.

## Upstream WebGPU weight scales

- `ggml-webgpu-upstream-scaled-matmul.patch` was reviewed against
  `7dca4a8daa01d1c040332dddd2cd236eab494e86`.
- Route scaled products around fusions that cannot apply the scale.
  Preserve F32 accumulation for scaled grouped expert products and the existing
  F16 fast paths for unscaled products. Indexed scale dispatches use expert IDs
  to skip inactive slots even for a single shared scale.
- Apply after the WebGPU fusion and grouped expert patches in
  both runtime variants. Recheck the source scale slots, group accumulator types,
  scheduler admission and WGSL dispatch bindings at each upstream update.
- Native recorder cases cover scaled fusion fallback and indexed
  weight scaling after direct and indirect dispatch. They check dispatch and
  bindings. Target GPU performance and numerical behavior require GPU tests.
- Using the upstream matrix kernels for scaled products is the alternative.
  Remove this patch when the affected fusion and grouped expert paths provide
  equivalent scale handling, or when those downstream paths are retired.

## Portable explicit subgroup matvec selection

- **Patches:** `ggml-webgpu-subgroup-size-control.patch`,
  `ggml-webgpu-subgroup-size-control-profile.patch`,
  `ggml-webgpu-subgroup-size-control-shared.patch`, and
  `ggml-webgpu-subgroup-size-control-wgsl.patch`. The WGSL patch represents the
  existing optional-Q8 annotations at their shader source. The shared patch
  retains its host helpers; its redundant generated Q8 header hunk has been
  removed. The source-equivalent WGSL patch and unchanged upstream emitter
  produce the same shader without patching generated C++ strings.
- **Accepted scope:** request real
  subgroup-size-control and S16 for existing guarded ordinary Q8_0/Q4_0/Q4_K
  matvecs when a variable advertised range contains16. Existing fixed AUTO,
  shape/layout guards, accumulators, indexed paths, bindings and ABI remain.
- **Integration:** append a checked final stage after shared byte loaders and
  checkpoint reads. Keep actual advertised capabilities. Typed healthy optional
  pipeline errors return canonical pipeline/decisions; other errors stop the
  device generation. Requested keys, callback lifetimes and device ownership are
  explicit, and warm hits add no optional scope/wait. Checkpoint GPU APIs and
  post-wait copies observe the same terminal state; empty reads remain no-ops.
- **Coupling:** pinned WebGPU SDK future/callback/error-scope APIs, private
  shader-library keys, device initialization and host launch decisions. Profile
  AUTO requested S16 uses codegen revision2 in the unchanged diagnostic v1 ABI.
- **No-patch alternative:** preserve existing fixed-width or cooperative kernels
  and omit explicit subgroup requests. No public force flag or artifact variant
  is added.
- **Validation and limits:** source/CPU contracts, SDK callback controls and small
  software-GPU numeric checks do not establish real variable-adapter, browser,
  target-model or target-device performance. Partial subgroups remain legal.
- **Removal:** upstream supplies portable explicit-width selection and safe
  optional-pipeline fallback, or the owner withdraws this performance requirement.

See [the v0.8.0 reference review](../docs/llama-v0.8.0-review.md) for previously reviewed
contracts and validation boundaries. The [338fce review](../docs/llama-338fce-review.md)
and [v0.7.0 review](../docs/llama-v0.7.0-review.md) remain historical context.

## Vision BF16 compatibility/performance

- **Patches:** `mtmd-webgpu-bf16.patch` and `mtmd-vision-bf16-runtime.patch`.
- **Accepted scope:** per-load immutable storage selection in the same runtime. Existing entries remain
  legacy-expand; explicit retain-checked uses original BF16 storage and rejects
  unreviewed roles/graphs/placement instead of retrying in F32 or on CPU.
- **Review and failure reporting:** a metadata-only candidate classifier and a
  caller-owned fixed-width report accompany a strict single-load entry point.
  The core never retries. Only dedicated preupload role-review refusals report
  completed cleanup for a host to consider one legacy retry. General I/O,
  allocation, backend, layout, cancellation and late graph errors are ordinary
  failures. An exhaustive inventory of the real upstream projector enum is
  compiled into the loader; new identifiers require an explicit review decision.
  Existing family changes still require role and graph review, not just enum coverage.
- **Muse Glimmer scope:** the original and 1.5 projectors share the reviewed
  transformer matrices and direct `mm_0_w`/`mm_1_w`/`mm_2_w` projection operands.
  At `79513e8fbb9d1d668b5d5f085789576aa077b061`, the 1.5 builder pools video
  activations before pixel shuffle and applies the same three matrix products
  to both images and video. BF16 interpolated positions, both temporal patch
  kernels, normalization and bias weights remain excluded. Synthetic CPU
  fixtures check direct left operands and retained placement in the pinned
  image and video graphs. Recheck the private fields and both paths on updates.
  Legacy expansion remains available. Drop the role checks when upstream
  supports equivalent strict BF16 retention and placement checks.
- **Gemma4UV scope:** `mtmd-retained-roles.h` accepts only the image `mm_input_proj_w` for this
  projector, not common layer weights, patch/position/norm weights or audio.
  The private-role contract and `models/gemma4uv.cpp` require review on
  upstream changes. No shader or upstream model-builder change is included;
  `legacy-expand` remains the no-new-role alternative. Native contract tests
  are not real-browser/12B model validation.
- **Integration:** one checked copy of the complete mtmd source/header subtree.
  All target translation units, including unity batches, read the same private
  model definition. Original non-unity source properties are retained; model
  builders are byte-identical copies. Thin API plumbing exists in every profile;
  WebGPU loader handling remains under `LCB_WEBGPU_BF16_PROJECTOR`. Immutable
  selection is model-owned and shared through const subcontexts. Unsupported
  GPU-retain vision fails at existing modality classification before allocation;
  audio-only and explicit CPU storage preserve upstream behavior.
- **Coupling:** retained upload/graph helpers use public ggml interfaces;
  `mtmd-retained-roles.h` enumerates pinned private model fields without accepting
  new roles automatically. Because weights load before compute subcontexts,
  retained uploads temporarily initialize a backend from the buffer-type device.
  The pinned WebGPU implementation shares that device's global queue with weight
  writes, so draining it preserves the existing 32 MiB charged upload budget.
  This same-queue property is not assumed for other backends. No-allocation,
  legacy, CPU and rejected initial callbacks do not create that backend. Queue
  drain precedes backend free and weight-buffer destruction on every exit.
  Extra backend bookkeeping is not a physical peak-memory improvement claim.
  The shared compute owner rolls back a partial constructor by resetting its
  scheduler before freeing distinct backends. Subcontexts borrow that owner and
  never free shared resources. Upstream shared warmup, compute locking and
  single-count compute memory accounting remain unchanged.
  Source contracts, compile-target checks, generated ABI and provenance expose
  this maintenance cost. Vendor sources and upstream shaders remain intact.
- **Compatibility:** ordinary assets contain both modes without extra variants
  or build directories. No global/TLS selector or post-load mutator is added.
  Upstream owns the graph-allocation failure check; preserve it unchanged.
- **No-patch alternatives:** keep established expansion, compatible weight
  formats, the existing CPU path or defer retention. Disabling the whole overlay
  also removes independent safety/diagnostics and can restore full-tensor scratch.
- **Validation and limits:** [storage design](../docs/webgpu-bf16-projector.md).
  CPU and synthetic native tests do not establish actual browser/model
  correctness, physical peak or equal speed. Defaults are not switched on that
  evidence alone. New shaders and wider role acceptance are separate scope.
- **Removal:** upstream supplies the required storage, safety and performance
  contract, or the owner withdraws the requirement; retire API/plumbing/tests
  coherently without changing immutable artifacts or unrelated overlays.

## Non-pthread Wasm mtmd threadpool compatibility

- **Patch:** `mtmd-non-pthread-threadpool.patch`.
- **Scope:** only non-pthread Emscripten normalizes the private shared mtmd
  threadpool request to one, taking the existing no-pool branch. Native and
  pthread requests are unchanged. This preserves single-thread model loading
  after upstream moved audio preprocessing into scheduler graphs. Public record
  layouts, audio arithmetic and model pipelines stay upstream.
- **Integration:** the final checked stage in the coherent mtmd subtree, applied
  in CPU and WebGPU modes. Guard actual `mtmd_threadpool_init` and CPU pool source;
  bridge-only normalization would miss direct generated exports.
- **No-patch alternatives:** require a threaded runtime or omit affected loads;
  neither preserves the existing non-pthread profile contract.
- **Validation and limits:** actual-helper controlled registry tests distinguish
  non-pthread, native and pthread branches. They do not establish successful
  model loading, browser audio quality or actual pthread worker execution.
- **Removal:** upstream safely handles the non-pthread pool request, or the owner
  changes the affected profile requirement. Remove patch, stage and report
  together while retaining unrelated BF16 safeguards.

The former `mtmd-audio-single-thread.patch` is retired: upstream removed its
shared and Parakeet worker loops in favor of scheduler-backed log-mel graphs.
The new DFT/F32 graph arithmetic is preserved. The former
`mtmd-vision-bf16-clip-runtime.patch` is also retired; its unsupported GPU-retain
check is consolidated into the common model-policy/classification overlay.
The active preparation recipe lists the current compiled overlays; previously
published artifacts retain their original bytes and identities.

## Emscripten WebGPU batched-write fallback

- **Patch:** `ggml-webgpu-emscripten-scalar-tensor-writes.patch`.
- **Scope:** leave only the optional buffer `set_tensor_n` hook NULL under
  Emscripten. The public batch API uses existing generic scalar/2D fallback;
  native hooks, upstream batch implementations, shaders and eager pipeline
  creation remain intact.
- **Reason:** the pinned batch shader binds the entire destination buffer and
  packs whole inputs, which can exceed storage-binding limits even for small
  writes into a legal larger buffer. Its parallel overlapping writes also lack
  the generic fallback's same-buffer-type input ordering.
- **Integration:** an independent checked final WebGPU stage after buffer-size
  compatibility. Scalar writes retain their queue order and unaligned-edge
  handling. This adds no global queue budget and does not replace the separate
  loader upload bound or 256-entry/4 MiB checkpoint readback contract. Existing
  grouping across different buffer types is unchanged.
- **No-patch alternatives:** defer this upstream update or restrict affected
  writes; neither preserves existing browser checkpoint behavior generally.
- **Validation and limits:** source-bound CPU controls check the hook, generic
  fallback, ordering and failures. Runtime build/smoke checks are recorded
  separately; they do not establish real-browser or model correctness.
- **Removal:** upstream batch writes meet binding, scratch, representation and
  overlapping-write contracts, or the compatibility requirement is withdrawn.

## Upstream audio generation

Generation, graph/state layout and public audio-helper headers follow the
selected upstream. The runtime adds no downstream final-frame waveform
optimization, automatic-language conditioning or capability query for those
extensions. Expanding that boundary requires a scope-specific upstream-patch
review. Future upstream support follows ordinary update review rather than a
patch that freezes older behavior.

## Other existing deviations

The Emscripten Asyncify/BigInt correction is an individual repository-root
`toolchain/patches/emscripten-asyncify-bigint.patch`, applied through the owned SDK
preparation boundary. It uses the same atomic, context-based file operation as
the declaration correction below; its behavior remains a separate patch policy.
The pinned link-option correction in `CMakeLists.txt` is another build workaround.
The same approval policy applies to expanding these changes. The Asyncify
correction remains separately reported.

### SDK declaration signatures

- **Patch:** repository-root `toolchain/patches/emscripten-typescript-signatures.patch`.
- **Scope:** correct SDK 6.0.9 `--emit-tsd` to use the same final `native_sigs`
  mapping as its JS generation, including explicit signature conversions and
  SDK helpers. MEMORY64 p/P slots use Number; non-converted i64 uses primitive
  bigint. Existing JSPI export selection and all generated runtime behavior
  remain unchanged.
- **Coupling:** the SDK declaration phase follows JS generation, which populates
  the conversion mapping. Preparation uses normal forward/reverse patch checks
  and atomic installation into an owned SDK. Patch content identity participates
  in cache partitions and toolchain provenance. Standard CMake link dependencies
  bind warm rebuilds to the SDK generator and signature definitions.
- **No-patch alternative:** defer the affected generated-type contract until
  upstream corrects it. Consumer casts, replacement types or changing the SDK's
  runtime Number conventions would not establish correct public declarations.
- **Evidence and limits:** an actual SDK C fixture, strict imports of its emitted
  declarations, and Node runtime checks cover 32-bit Asyncify, 64-bit direct and
  64-bit JSPI exports, including actual i64 rewind. These are not browser/GPU or
  model-inference tests.
- **Removal:** retire the patch and preparation once upstream generates the
  matching signatures; keep the actual generated-type/runtime regression cases.

### Dawn WebGPU future registry

- **Patch:** repository-root `toolchain/patches/emdawnwebgpu-completed-futures.patch`
  for the pinned Dawn WebGPU port, `v20260908.214631`.
- **Scope:** release JavaScript registry entries after their completion callback
  returns. An existing timed waiter owns its Promise, and a future waiter can
  recognize the completed ID through the port's missing-entry branch.
- **Coupling:** as part of the shared toolchain preparation, the verified Dawn
  archive is patched in staging. Port JavaScript is a content-sensitive WebGPU
  link input. The archive, patch and effective link source have separate
  identities in the toolchain build path.
- **Alternative:** retain synchronous creation for optional prefill pipelines
  until spontaneous completion can be used without accumulating registry entries.
- **Evidence and limits:** a small actual-port Node fixture exercises Asyncify
  wasm32 and JSPI wasm32/64, including pipeline success and error, pending and
  completed waits, map overlap, and repeated device creation. The fixture uses
  controlled JavaScript promises and a software WebGPU adapter. Browser model
  latency is outside its scope.
- **Removal:** retire the patch and its preparation once the pinned port
  reclaims completed future entries. Keep content-sensitive port relinking.

## Inventory and publication

The runtime preparation recipe, CMake hooks and updater preflight select these
patches. Preparation receipts record the actual patch paths/digests, affected
files, selected inputs and final outputs. Publication compares those facts with
the source-bound build inputs. Keep source changes in this reviewable inventory;
do not hide a divergence in an unrelated generator or helper. A successful
preflight is not proof of numerical or browser compatibility.

Removing source changes cannot alter an already published artifact. Rebuild,
validate, and publish the cleaned source; update consumers to that actual new
artifact through their normal verified update flow. Do not republish an existing
commit with different bytes or invent a future artifact identity.

## Generated browser Wasm URL annotation

- **Accepted scope:** every ordinary browser profile, including CPU, receives one `/* @vite-ignore */` comment
  immediately before the first argument of the generated sibling Wasm URL.
- **Integration:** `annotateBrowserModule` in `runtimes/llama-cpp/tools/build.ts`
  runs after the normal link. A JavaScript syntax tree identifies the single
  literal `new URL("core.wasm", import.meta.url)` boundary, allowing equivalent
  parentheses and literal spelling. Comments, strings and unrelated asset URLs
  are not Wasm targets. Unsupported or multiple Wasm URL expressions require
  review. The annotation is inserted at the original argument offset without
  printing the syntax tree; every other generated byte is preserved. An existing
  directive comment makes a skipped-link rerun a no-op. This recognizes the known
  SDK syntax, rather than resolving arbitrary JavaScript URL construction.
  Test variants, native builds, upstream sources and the SDK are unchanged.
- **Behavior and cost:** Vite no longer discovers/copies this Wasm from that URL
  in the default browser entry. Hosts explicitly deploy it, provide `locateFile`,
  or supply `wasmBinary`. Runtime acquisition/fallback code is unchanged. An
  Emscripten output-shape change requires review of this boundary, without a
  whole-module hash allowlist or a new distribution variant.
- **Evidence:** per-build provenance records actual input/output byte counts and
  hashes and whether preparation was a no-op.
  Publication inventories and consumer reports retain that generated processing;
  unit fixtures do not establish compilation or browser/GPU success.
- **No-annotation alternatives:** external raw asset deployment, a build-tool
  integration that handles the generated module as a prebuilt chunk, or retaining
  bundler-managed sibling copying. These have different output-ownership costs.
- **Removal:** remove the preparation and its build/report/cache integration if
  upstream emits the needed hint, or if hosts no longer need this asset boundary.
  See [browser host integration](../docs/browser-host.md).

## Retired WebGPU MoE direct selected-slot overlay

- **Retired patch:** `ggml-webgpu-moe-direct-slot.patch`.
- **Reason:** v0.7.0 implements the same selected-slot vector-kernel dispatch
  upstream, including broadcast addressing and trailing-workgroup guards.
- **Removal:** patch, option, preparation, CMake include override and old overlay
  tests were removed together. The upstream-generated shader header is used by
  every WebGPU profile. Separate source/dispatch and stale-header tests remain.
- **Reporting:** the retired patch is absent from the active preparation recipe.
  Existing published manifests and identities are not rewritten.
- **Review and limits:** [MoE retirement](../docs/moe-direct-slot.md) and
  [v0.7.0 source review](../docs/llama-v0.7.0-review.md). No v0.7.0 hardware-GPU
  throughput claim accompanies the removal.

## Same-device WebGPU tensor copy

- **Patch:** `ggml-webgpu-same-device-tensor-copy.patch`.
- **Purpose:** eligible buffer copies avoid the generic host read/write fallback.
- **Scope:** existing optional copy hook with same-device/layout, byte-range,
  resource-identity, alignment and usage checks. No model or checkpoint policy.
- **Integration:** shared checked build-tree source for every WebGPU profile;
  ordinary build and publication paths, without a separate optimization option.
- **Inputs, tests and limits:** reviewed v0.7.0 backend/queue and fallback contracts
  and pinned Dawn headers. See [design and tests](../docs/webgpu-tensor-copy.md).
  Mock/header checks do not certify browser/GPU correctness or performance.
- **No-patch alternative:** the upstream copy hook checks buffer type, device
  and alignment, but lacks the range, usage and resource alias checks above.
- **Removal:** equivalent upstream behavior or withdrawal of the requirement;
  remove patch, preparation, hook, tests and provenance entry together.

## WebGPU parameter upload batching

- **Patch:** `ggml-webgpu-batch-param-uploads.patch`.
- **Scope:** aligned parameter uploads at existing submission boundaries; no
  tensor/weight upload, synchronization or shader changes.
- **Integration:** composed with tensor copy in the shared build-tree translation
  unit for every WebGPU profile. CPU profiles remain unchanged.
- **Cost:** bounded CPU mirror and padded upload bytes. Fewer calls alone are not
  a speedup claim. Source, patch and combined-output identities are checked.
- **Tests, alternatives and removal:** [parameter upload batching](../docs/webgpu-param-upload-batching.md).

## Same-queue blocking WebGPU readback

- **Patch:** `ggml-webgpu-ordered-readback.patch`.
- **Scope:** register a blocking `get_tensor_async` hook. For a nonempty read from a WebGPU buffer on the backend's own queue, skip the generic fallback's preliminary queue wait and use the existing copy, submit and blocking map. Foreign buffers retain the preliminary synchronization. The public getter skips zero-byte reads before calling the hook. The hook returns only after the destination has been filled; it is not a nonblocking readback API.
- **Integration:** apply after the other WebGPU source overlays to the checked build-tree translation unit for every WebGPU profile. CPU profiles and the pristine upstream checkout are unchanged. Review the generic backend and queue contracts and selected SDK declarations. Preparation records the source, patch and final output identities.
- **No-patch alternative:** retain the existing extra synchronization before each async fallback read or wait for an equivalent upstream implementation.
- **Validation and limitations:** source-bound deferred queue tests exercise ordering, ranges, destination lifetime and failure paths; full source syntax checks use the pinned headers. These checks do not establish browser correctness, device-loss recovery or target-device speedup. The queue-order assumption must be validated on the target browser and GPU.
- **Removal:** upstream provides equivalent behavior or the owner drops this optimization; remove the patch, preparation, build wiring, tests and provenance entry together.

## Ordered WebGPU async tensor copies

- **Patch:** `ggml-webgpu-async-tensor-copy.patch`.
- **Scope:** implement the existing optional copy hook for checked same-queue WebGPU copies and CPU-to-WebGPU uploads. CPU producers are synchronized before their host bytes are uploaded; unsupported devices, layouts, ranges, aliases or usages retain generic fallback. Queue ordering and the existing buffer-copy checks remain in force.
- **Integration:** apply in the checked build-tree WebGPU translation unit for WebGPU profiles; review the generic backend, buffer and scheduler contracts and record patch, composition input and output identities. CPU profiles and upstream source are unchanged.
- **Validation and limits:** source-bound CPU queue and scheduler fixtures cover accepted and rejected paths, producer completion, offsets, alias and fallback, with full source syntax checks against pinned headers. Software GPU checks do not establish browser correctness or target-device speedup.
- **No-patch alternative:** use the existing generic copy fallback or wait for equivalent upstream support.
- **Removal:** upstream supplies equivalent behavior or the owner drops the optimization; remove patch, preparation, build wiring, tests and provenance together.

## Optional WebGPU host-input snapshot

- **Patch:** `ggml-webgpu-host-input-snapshot.patch`.
- **Scope:** add a versioned optional registry contract between the scheduler and the WebGPU provider. For a single-copy, event-free split with a non-weight host input, the scheduler may try the callback before its existing wait. The first input in each split retains the original wait path, bounding queued work even across repeated prefill calls without output readback; only later inputs may skip their waits. Success synchronizes the CPU producer, snapshots the source bytes before returning, and orders the upload on the destination compute queue. Unsupported or absent callbacks retain the existing scheduler path. Host weights, multi-copy rotation and event paths retain their original behavior.
- **Integration:** every WebGPU profile compiles checked build-tree copies of both `ggml-webgpu.cpp` and the scheduler's `ggml-backend.cpp`, plus their shared private contract header. The latter is a downstream registry semantic ABI and affects the scheduler in the WebGPU-enabled build; public backend structures and bindings are unchanged. CPU-only profiles and pristine upstream sources remain unchanged. Pinned source, registry, allocator and backend contracts, patch and all output identities require review on drift.
- **Validation and limits:** source-bound scheduler/provider tests and target-configuration checks cover callback discovery, eligibility, fallback, ordering and producer lifetime. These checks do not establish browser/device-loss behavior, production model quality or target-device speedup. Existing backend and scheduler lifetime and synchronization obligations remain in force.
- **No-patch alternative:** retain the existing scheduler waits and narrow async-copy hook or wait for equivalent upstream support.
- **Removal:** equivalent upstream support or withdrawal of the optimization; remove patch, preparation, target replacement, tests and provenance together.

## Reusing graph reservations with explicitly included leaves

`ggml-alloc-unused-leaf-reuse.patch` uses the existing tensor-capacity check on
graph leaves before reusing a reservation. Explicit graph inputs may be reserved
without a reading node. Their size and ownership can change while the graph's
node and leaf counts stay the same. Size-only reservations calculate tensor
assignments without backing them with newly needed buffers. Allocation
requires a real reservation before using those assignments.

The check runs in all prepared profiles. Single-buffer allocation can reserve
again automatically. The existing multi-buffer path reports that a new
reservation is needed, preserving caller-supplied buffer assignment. The native
fixture covers growth, reuse within capacity, externally allocated leaves
that become allocator-owned, and size-only reservations before first allocation
or after growth invalidates previously allocated buffers. Remove the overlay
when upstream checks leaf capacity and materializes size-only plans before use.

## Destination wait for active inputs

- **Patch:** `ggml-scheduler-host-input-anchor.patch`, after the ordered
  split readback overlays.
- **Scope:** a tensor from an inactive graph branch can occupy the scheduler's
  first allocated input slot. When an ordinary required copy has completed a
  full destination wait, later eligible inputs can use the existing snapshot
  contract in that execution of the split.
- **Integration:** only the checked scheduler source used by WebGPU profiles
  changes. Event waits and prefetched or asynchronous-host inputs cannot
  establish this anchor. Host weights and ordered CPU readback retain their
  existing paths. The wait state belongs to one split execution.
- **Validation:** native scheduler tests cover inactive and active first slots,
  callback availability, CPU producer completion, repeated submission with
  input overwrite, and retry after a graph failure following the copy phase.
  They verify the copied bytes, binding offsets and bounded queue growth
  alongside wait counts.
- **Removal:** remove with the snapshot overlay when upstream handles equivalent
  input ordering and destination reuse.

## Zero-byte CPU views after a destination wait

- **Patch** `ggml-webgpu-anchored-empty-host-input.patch` against llama.cpp
  b12973, after the active-input anchor, in both WebGPU modes.
- **Scope** A single-copy split can acknowledge a required zero-byte view
  from a synchronous CPU backend using the existing snapshot capability after
  the destination backend has completed a full wait in this split execution.
  The provider checks the source view and destination allocation, layout,
  valid ranges, and destination device identity. The acknowledgement records
  no transfer or queue operation. A leading empty view keeps its original waits.
  User inputs, host weights, and foreign or asynchronous backends keep their
  existing paths. Ordinary asynchronous copies retain their original contract.
- **Alternative** Omit the patch and take the scheduler's existing wait and
  copy fallback for empty inputs.
- **Validation and removal** The native transfer fixture exercises the real
  scheduler and provider with a recorded queue and compares completion waits,
  writes, submissions and source reuse. Browser timing is separate. Remove when
  the upstream scheduler provides equivalent handling of zero-byte inputs.

## Bounded WebGPU bind-group reuse

- **Patch:** `ggml-webgpu-bind-group-cache.patch`.
- **Scope:** retain up to 8192 bind groups per backend context by graph dispatch position, with at most 16 buffer entries per group. Reuse requires matching pipeline, group index, every binding number, buffer identity, offset and size; the parameter arena binding is included. Unsupported or larger bindings bypass the cache, and parameter uploads and dispatches remain unchanged. Shorter graphs trim unused tail entries.
- **Lifetime:** a device-global generation advances before backend buffer destruction; each context clears stale entries before its next lookup. Cache entries hold WebGPU references, but do not change the existing scheduler's obligation to keep in-flight resources valid. The limits bound counts, not retained GPU memory in bytes; references may keep resources alive until eviction, invalidation or context teardown. Device loss and allocation failure recovery are unchanged.
- **Integration:** apply to the build-tree WebGPU translation unit after ordered readback. Review upstream source, generic backend contracts and Dawn declarations; record patch and composition identities. CPU profiles and the upstream checkout are unchanged.
- **No-patch alternative:** create a bind group for each dispatch as upstream does, or wait for equivalent upstream reuse.
- **Validation and limits:** complete-source native queue and lifetime fixtures cover key equality, position, generation, bounds, fallback and parameter uploads, and the complete composed source is syntax-checked against pinned headers. These checks do not establish browser correctness, actual model hit rate, VRAM savings or target-device speedup.
- **Removal:** upstream supplies equivalent reuse or the owner drops this optimization; remove patch, preparation, build wiring, tests and provenance entry together.

## Single synchronization for WebGPU sampler reads

- **Patch:** `llama-sampler-single-sync.patch`.
- **Scope:** in `llama_sampler_sample`, synchronize the context once before reading its internal sampled outputs and counts. If sampled logits are absent, use the existing ordinary logits fallback after that synchronization. Public getters keep their original behavior. CPU profiles retain the upstream sampler.
- **Integration:** for every WebGPU profile, prepare a checked build-tree sampler translation unit and replace its source on the existing llama target. The selected upstream commit and accepted patch identify its inputs; actual input/output bytes are recorded as provenance. Public upstream declarations and complete prepared translation-unit compilation check type compatibility. The sampler remains independent of the model, loader and mtmd overlays; upstream source is unchanged.
- **Evidence and limits:** the baseline tiny-model Wasm observation found five queue-completion calls during one sampling operation with no intervening enqueue. Typed native fixtures exercise 107 output, sampler and scheduler cases, including public getters and the logits fallback; the complete prepared sampler is compiled with actual upstream headers. Harmless source comments remain accepted, while patch conflicts and incompatible dependency types fail. These checks do not establish target-browser correctness, model quality or throughput improvement.
- **No-patch alternative:** retain the upstream public getter synchronization behavior or wait for an equivalent upstream implementation.
- **Removal:** upstream provides equivalent synchronization or the owner drops the optimization; remove patch, preparation, target replacement, tests and provenance entry together.

## Greedy sampling directly from raw logits

- **Patch:** `llama-sampler-raw-greedy.patch`, after `llama-sampler-single-sync.patch`.
- **Scope:** normal and profiling WebGPU builds skip construction of the vocabulary-sized candidate array for raw logits with a bare CPU greedy sampler or a chain containing only that sampler. The scan holds the first maximum, ignores later NaNs and keeps token zero when its logit is NaN. Wasm SIMD reduces four interleaved streams, merges lane winners using the lower token ID for ties, then scans the scalar tail. Chain timing and acceptance still run. Chains with additional samplers and backend-produced sampled outputs follow the existing path.
- **Evidence and limits:** the prepared sampler matched the existing greedy selection for synthetic inputs with ties, infinities, signed zeros and NaNs on native, Wasm32 SIMD and Wasm64 SIMD. A native synthetic model exercised `llama_sampler_sample`, chain acceptance, scratch allocation and the top-k fallback. These checks cover the host selection step. GPU computation and logits readback are unchanged, and end-to-end performance on physical devices remains unmeasured.
- **No-patch alternative:** materialize the candidate array and run the upstream greedy sampler.
- **Removal:** remove the patch and its recipe entry when upstream can select directly from full-vocabulary logits with the same semantics.

## Greedy sampling constrained by a grammar

- **Patch:** `llama-sampler-grammar-greedy.patch`, after `llama-sampler-raw-greedy.patch`.
- **Scope:** for raw logits and a built-in CPU grammar followed by greedy, validate the first maximum against the existing grammar. An accepted maximum can bypass full-vocabulary candidate staging and grammar masking. Rejected candidates and ambiguous nonfinite maxima use full filtering. Selection with other sampling stages or backend-produced outputs follows the existing path.
- **Integration:** use the prepared sampler in normal and diagnostic WebGPU builds. The grammar probe reads the current grammar state. The ordinary sample path accepts the selected token once, advancing that state.
- **Validation and limits:** a native contract uses the prepared sampler and real vocabulary loader to compare public sampling with full grammar filtering across accepted and rejected maxima, ties, lazy activation, EOG, nonfinite rows, and backend-produced token IDs. A rejected probe incurs a vocabulary scan before full filtering. Physical-device throughput and the rate of accepted probes remain unmeasured.
- **No-patch alternative:** stage every logit and run full grammar filtering before selecting a token.
- **Removal:** remove the patch and its recipe entry when upstream can skip equivalent candidate work while preserving grammar state and greedy selection.

## Stochastic sampling constrained by a grammar

- **Patch:** `llama-sampler-ranked-grammar.patch`, applied to the prepared WebGPU sampler.
- **Scope:** An active built-in host grammar and the stock top-k 40, top-p, temperature, distribution chain can filter raw logits in ranked groups of up to 256 candidates. Keep one extra bound for omitted candidates. The distribution sampler runs once on the same ordered top 40 whenever every selected score is strict and the omitted bound is lower.
- **Contract:** Keep the original logits and grammar state. The ordinary sample function accepts only the final token. Ambiguous ties, nonfinite scores apart from masked negative infinities, unsupported chains, or too few eligible candidates use existing full-vocabulary filtering. A failed probe adds a scan and bounded grammar checks to that filtering. The WebGPU build uses existing buffer reads, and the CPU recipe stays unchanged.
- **Validation:** Compare public sampling with full grammar masking and the same initial distribution state. Cover staged expansion, insufficient candidates, ties, EOG, unchanged synchronization counts and equality of the generator state. Published browser throughput requires a matching model and tools measurement.
- **Removal:** Remove when upstream filters a certified prefix for the same existing host chain without changing selection, state, or fallback behavior.

## Native sampling and logits timing in the GPU profile

- **Patches:** `llama-webgpu-profile-sample-phases.patch`, after `llama-sampler-grammar-greedy.patch`, and `llama-webgpu-profile-logits-timing.patch`, after native or Wasm context selection.
- **Scope:** the GPU profile emits one `webgpu_phase_v1 sample` record per successful native sample and `webgpu_phase_v1 logits` for an existing raw output retrieval in decode. Sample routes distinguish backend tokens, raw greedy, grammar probes that select a token, and full candidate filtering. Records omit token IDs, scores, and prompt data.
- **Timing:** sample records use native microseconds for synchronization, preparation, application, and acceptance. Grammar time is included within those containing phases. Raw logits retrieval includes the time spent waiting inside the backend call when that call blocks.
- **Grammar ranks:** `llama-webgpu-profile-grammar-rank.patch` compares the immutable full logits with the grammar-masked row for a sampled request. It reports the number of grammar-eligible candidates and the raw rank needed to establish a strict top 40. Tied, nonfinite, reordered, unavailable and lazy-waiting inputs have explicit outcomes. Observation time is reported separately within the measured application phase. The diagnostic keeps no token IDs, logits or grammar state in its output.
- **Integration:** the diagnostic-only prepared source uses synchronous stderr, matching the existing GPU profile observation path. Each record starts on a fresh line even when an upstream log omits a newline. It reuses the original synchronization, buffer retrieval, grammar, and accept calls. Ordinary and CPU build recipes do not include these patches.
- **Removal:** remove the patch and its profile recipe entry when an equivalent upstream diagnostic supplies these timings.

## Bounded synchronous WebGPU model upload

- **Patch:** `llama-model-loader-webgpu-chunked-upload.patch`.
- **Scope:** only the existing non-mmap/non-host synchronous fallback for the
  default WebGPU buffer uses bounded reads. In this source tree, the normal build
  enables this path in every WebGPU profile; CPU profiles retain the upstream
  loader.
- **Approval policy:** the user decides whether adoption justifies the continuing
  upstream-maintenance cost; normal build routing does not grant that approval.
- **Why a patch:** the current loader allocates one read vector per whole tensor;
  backend offset uploads already work, but no upstream loader setting bounds it.
  No-patch alternatives are retaining that allocation or waiting for upstream.
- **Integration:** reuse ordinary WebGPU source preparation and its CMake hook to
  replace only `src/llama-model-loader.cpp` on `llama`. No additional options,
  variants, workflow inputs or publication gates. CPU builds stay upstream.
- **Dependencies:** the selected loader, file-reader implementation, backend/API
  declarations and target widths. The private coherent source tree keeps these
  consumers consistent. Updater preflight and publication use the same typed
  preparation. Review changed ownership, read and upload behavior rather than
  treating every changed input digest as incompatibility.
- **Behavior:** retain at most 8 MiB of explicit read-vector storage, complete
  quantization blocks and four-byte intermediate upload alignment. A loader-local
  helper carries a provisional 32 MiB charged upload budget across tensors. Each
  chunk, including a smaller aligned or tail chunk, reserves its actual payload
  plus 24 bytes before `tensor_set`; exceeding the
  remaining budget drains the actual destination device first. Device handoff,
  final partial batches, callback cancellation and ordinary C++ exceptions drain
  pending work, and the helper releases its backend through RAII. No global
  tensor-set, inference or WEIGHTS-buffer waits are added. Other buffer types and
  backends retain their existing upload behavior and optional validation. A
  smaller aligned chunk can admit four charged uploads per batch, but is selected
  only when it preserves read/upload counts and does not increase the projected
  `(wait count, pending charge)` state. Pure constant-time selection accounts for
  the current queue or a device handoff; it does not acquire or wait for a backend.
- **Validation/limits:** compilation checks the actual complete loader/helper
  against the selected upstream headers. Important behavioral properties are
  pre-write reservation, cross-tensor/device accounting, auxiliary charges,
  overflow, cleanup and initialization failure. A copied helper is not evidence
  that the production loader uses it. The 32 MiB bound covers charged loader
  uploads, not total Wasm, process, driver or GPU memory. Upstream direct-I/O
  bounce buffers are outside both stated bounds; the Windows branch is not
  compiled in browser builds. Actual pending peaks can rise from three to four
  chunks within the cap. Lower read-vector maxima do not establish unchanged
  physical or Wasm high-water memory. Cancellation cannot interrupt a hung wait;
  graceful OOM/device-loss recovery is not claimed. See
  [bounded WebGPU model uploads](../docs/webgpu-model-upload-budget.md).
- **Removal:** equivalent upstream support, withdrawal of the requirement, or costs
  exceeding measured benefit; remove this patch and its entries in the shared
  preparation, hook, tests and provenance without disturbing other overlays.


## Single-token WebGPU SSM convolution

- **Patch:** `ggml-webgpu-ssm-conv-single-token.patch`.
- **Scope:** select one token lane for SSM_CONV when output tokens per sequence equal one; retain eight lanes otherwise. Channel block size, scalar/length-four arithmetic, upstream WGSL source-file bytes and bounds checks remain unchanged. The preprocessed shader workgroup size changes for single-token input. Include the selected width in the existing pipeline cache key, equality/hash and dispatch decisions.
- **Integration:** the ordinary `LCB_WEBGPU` source preparation emits a checked `ggml-webgpu-shader-lib.hpp` beside its existing WebGPU source copy. It does not emit `ggml-wgsl-shaders.hpp`; the upstream-generated header remains authoritative after MoE overlay retirement. No new workflow, profile, variant or feature switch.
- **Dependencies:** the selected WebGPU factory/header and `ssm_conv.wgsl`. Review token-width specialization, source bounds and key ownership on upstream changes. Preparation records actual patch/input/output identities.
- **Evidence and limits:** isolated shader correctness and tiny LFM full-runtime tests pass on software WebGPU adapters, including both pipeline creation orders and full/partial checkpoint restoration. Those tests do not establish production model quality, physical GPU occupancy or a Mac throughput improvement. Other MoE operators are not modified.
- **No-patch alternative:** retain the existing eight-token launch for decode. The change removes inactive logical token lanes; it does not guarantee a performance improvement.
- **Removal condition:** remove this preparation/header patch when upstream selects an equivalent single-token workgroup and the same supported profiles pass correctness and device validation, or when the owner drops the optimization.

## Qwen4Exp file-backed per-layer embedding rows

- **Patch:** `qwen4exp-file-backed-rows.patch`.
- **Approval scope:** the project owner's request to implement the reviewed
  Qwen3.8 browser design after explicitly discussing llama.cpp patch size.
  This authorizes this Qwen4Exp table path, not unrelated model/backend work.
- **Base:** v0.7.0, `620d2225cc436ab0b001e3200e590e3b286ef9ab`.
  Preparation records the selected source and final coherent outputs.
- **Reason / alternatives:** this table is 26.82 GiB in the investigated model,
  larger than the current 16 GiB Wasm64 linear memory limit. Existing mmap-based
  lazy reading is not provided by the browser file adapter. Deferring the model,
  changing its quantization, or using native inference avoids a downstream patch,
  but does not implement the requested browser path. Native threaded pread work
  cannot be copied unchanged to a non-pthread browser runtime.
- **Scope:** Qwen4Exp PLE (Per-Layer Embedding), 64-bit profiles,
  `LCB_FILE_BACKED_PLE` plus per-load `LLAMA_LOAD_MODE_NONE` /
  `LLAMA_LAZY_MODE_ON`. Non-Qwen4Exp stays eager for this combination; explicit
  mmap/AUTO behavior is unchanged. Export of a file-backed model is rejected
  before creating an incomplete output. Other weights,
  n-gram hash computation, downstream graph, GGML kernels and public llama.h
  remain unchanged. Shared model header users compile coherent build-tree copies.
  Before publication, a retained descriptor is matched by stable filesystem
  identity to exactly one entry in the original public file array. Missing or
  ambiguous matches fail instead of exposing a compacted internal file index.
  The leaf `file-backed-identity.h` is copied into that same header universe and
  included in compiled-source, coherent-set and supporting-source provenance.
  The private loader layout and public source-index contract are unchanged.
- **Validation / limitations:** see `docs/file-backed-rows.md`. Synthetic native
  graph equivalence is not a real-model WebGPU inference claim.
- **Removal condition:** pinned upstream offers a tested non-mmap bounded row
  reader with compatible ownership and browser behavior, or the owner drops
  the requirement. Re-run lifetime, split, graph equivalence and browser tests
  before removing the overlay and retiring the versioned consumer handshake.


## Qwen4Exp PLE n-gram hash prefix

- **Patch:** `qwen4exp-ple-prefix-hash.patch`.
- **Scope:** reuse each uint64 XOR prefix while computing the next n-gram's row
  IDs in `llm_graph_input_qwen4exp_ple::set_input`. This removes one temporary
  vector per token. Keep the existing token selection, KV history lookup, EOS
  behavior, per-head modulo, offsets, and row order.
- **Integration:** apply to the shared model source in the ordinary preparation
  recipe. Both resident and file-backed PLE use this row-ID loop before their
  storage paths diverge. No runtime option, ABI change, or new profile is needed.
- **Alternatives:** retain the pinned upstream loop and defer until upstream
  reuses prefixes. The public API cannot replace the model's row-ID computation.
- **Coupling:** review the hash arithmetic, valid n-gram range, predecessor order,
  and EOS policy when updating llama.cpp. Remove the exception when the upstream
  loop does the same work or when its maintenance cost outweighs the host gain.
- **Evidence and limits:** at b12973, independent CPU comparisons against the
  original loop returned identical row IDs. The same check covered empty batches,
  EOS, unsigned multiplication wrap, missing history and simulated replay. The
  CPU microbenchmark measures the shared hash loop and its allocations. Runtime
  latency depends on the remaining graph, file reads, and device execution.

## QSA all-pools selection

- **Patches:** `qwen4exp-all-pools-selection.patch` and
  `qwen4exp-host-all-pools-mask.patch`.
- **Accepted scope:** skip redundant ranking for a dense mask when every
  padded candidate pool fits the selection budget, preserving the exact
  visibility and index-range guards. Ordered row lists retain upstream ranking
  even when all pools fit because the consumer observes the selection order. No model repository, quantization-name or device-name branch is used;
  no longer-context GPU kernel is bundled here.
- **Why / alternatives:** the pinned graph scores and ranks candidates even when
  every padded pool fits its budget. No existing runtime option removes that
  redundant work. Keeping the upstream graph, or deferring until equivalent
  upstream support, avoids this maintenance cost.
- **Dependencies:** the selected upstream Qwen graph, model declarations and
  cache/mask behavior. Positive rectified scores, zero/-infinity visibility, and set-valued use of
  selection are required. Raw/pooled key updates and the ranked path stay intact.
  Selection sharing requires the same graph-local pool input and mask type;
  upstream's F16/F32 selection, fused ranked mask and scatter fallback are retained.
  Single-token decode with up to 8,192 KV cells fills the shared input mask
  directly from the host pool and tail tables. The per-device upload is bounded
  to 32 KiB and the mask remains one scheduler input across attention layers.
  Prefill uses the same host tables for one cache stream when the first QSA
  layer's pooled cache is on its WebGPU device and KV offload is enabled. The
  prefill mask has up to 8,192 KV cells per row and at most 1 MiB of payload.
  Other placements and larger masks keep the graph-based construction.
- **Integration:** `LCB_QSA_ALL_POOLS` is independent of file-backed PLE. A single
  private `qwen4exp.cpp` is composed after that optional overlay, keeping its
  model header layout. Source is not edited in the vendor checkout. Build commands,
  updater preflight and per-profile final-source provenance cover both variants.
- **Validation / limits:** native full-model parity on small Q3_K/Q4_K/F16
  fixtures, operation coverage, state/sequence/mixed-input cases, configuration,
  provenance and negative controls. F16/F32 host prefill masks were checked
  against the graph-based path with synthetic models, including cache reuse,
  stream changes, and the size limit. Upload bytes depend on scheduler placement
  of the original mask operations. See `docs/qsa-all-pools-selection.md`.
- **Removal condition:** equivalent upstream selection, semantic inputs no longer
  meeting the proof, or withdrawal by the owner. Remove the option, preparation,
  hook, exception and reporting together without disturbing file-backed rows.

## Ranked QSA on WebGPU

`ggml-webgpu-qsa-one-tile-sort-mask.patch` extends the private F16 mask
path on Apple devices whose existing sort uses one 1,024-lane tile.
At the four measured cache/pool combinations, the same descending
network and validity rules produce the mask directly. The ranked IDs
must have only the adjacent mask reader. All bound ranges must belong
to the active WebGPU device, be aligned, and be disjoint within each
physical buffer. Keep the existing three launches when this proof or
optional pipeline creation fails. Native recording verifies dispatch
and cache/profile boundaries. Isolated physical replay verifies F16
bits and GPU timing. Remove this patch when upstream can fuse the same
mask without making ranked IDs or tensor storage observable.

- **Patches:** `ggml-webgpu-qsa-ranked.patch`,
  `ggml-webgpu-qsa-ranked-subgroup8.patch`, `ggml-webgpu-qsa-radix-topk.patch`,
  `qwen4exp-ranked-qsa-webgpu-placement.patch`,
  `ggml-webgpu-qsa-direct-indexer.patch`,
  `ggml-webgpu-qsa-direct-short-batch.patch`,
  `ggml-webgpu-qsa-direct-shared-queries.patch`,
  `qwen4exp-qsa-direct-indexer-order.patch`,
  `ggml-webgpu-qsa-stock-ties.patch` and
  `qwen4exp-qsa-stock-ties-mask-only.patch`.
- **Accepted scope:** score ranked pools and build the attention mask on the
  WebGPU device that holds the pooled key cache. The graph admits the actual
  batch layout and device limits. When just the mask is unsupported, retain
  device scoring and ranking and use the existing scatter graph.
- **Why / alternatives:** the pinned WebGPU backend cannot score these pools
  itself. The scheduler transfers pooled keys to the CPU, and the resulting
  selection flows back to GPU attention. The upstream CPU-scoring path remains
  available for other shapes and placements.
- **Dependencies:** the Qwen sparse attention graph's packed 128-dimensional,
  four-head scores, positive head weights, and 0/-infinity visibility. The
  direct mask implementation uses 512 picks, four cells per pick and three tail
  cells, and preserves F16 or F32 mask bits. The private op-parameter marker
  limits admission to that graph. Tiled prefill requires at least 8 KiB of
  workgroup storage. Single-token subgroup scoring requires the device's
  subgroup feature, WGSL subgroup ID, and an advertised width of 16 or 32.
  Its portable alternative uses the same bindings. Both WebGPU providers
  compile the same shader sources.
- **Direct cache reads:** at 4096 or more pools the subgroup scorer can read
  the F16 cache through the gather's I32 row indices for single-token decode
  and for single-sequence batches of two to eight text tokens that request
  every logits row and have enough recurrent rollback capacity. A batch
  with this shape can use the kernel regardless of which caller built it.
  The kernel shares one key load across its queries and reproduces the
  single-token dot product at the same participating subgroup width. Batches
  of five to eight tokens use a separate shader on adapters with a fixed
  advertised width. Batches of two to four tokens use a four-query tile.
  Prefill with just the final logits row uses the portable scorer's fixed
  logical-32 reduction. Each cache row view has
  128 elements. Its byte offset and stride are 256 and 512 for the legacy
  layout, or 0 and 256 for the compact layout. From 4096 pools, single-token
  decode places the weight fill ahead of the fusion. At 2112 to 4032 pools the
  single-token ranked graph keeps the weight fill between the gather and
  scorer. This shape reuses the existing direct scorer and the intervening
  fill is encoded before it, as in the short-batch path. The graph order and
  allocator reservations are preserved.
  For a single token on adapters with a fixed advertised subgroup width of 16
  or 32, each lane reuses its query values across four pools. This covers 32
  pools per workgroup. It preserves each pool's slot within its original
  eight-pool tile and uses the same accumulation order at the same effective
  subgroup geometry. The variant uses the same buffer ranges and falls back
  to the ordinary direct scorer when its pipeline is unavailable.
  Other readers, invalid or overlapping bindings, and rejected optional
  direct scorers keep the ordinary gather and scorer. The scheduler can still
  reserve the gather tensor's storage.
- **Ranking:** the QSA mask observes the selected set. At eligible shapes,
  radix cutoff selection packs the result using scratch space inside the
  existing TOP_K reservation. The sort path remains available when limits or
  optional pipeline compilation require it. Other TOP_K users retain their
  existing output behavior.
- **Intermediate decode:** one token at 2112–8191 pools can use the cutoff
  selector when the adjacent marked fused mask in the active slice is the
  rank's only reader. The cutoff replays
  the original bitonic comparisons only for the stock tile containing a
  partially selected visible tie. NaNs and subnormals select the complete
  original sort plan on the device. A scoped 192-byte indirect dispatch
  buffer is cached per provider. The rank tensor reservation is unchanged.
  Missing resources, unsupported limits or insufficient batch slots select
  the original sort.
- **Validation / limits:** compare scheduler placement and buffer admission at
  generation and prefill shapes, and exercise both mask types with invisible
  candidates and tail cells. Other accepted radix shapes can keep a different
  equally scored pool at the selection threshold. The intermediate decode
  path preserves the original visible selection and tests both active and
  inactive dispatch grids. Timing from a recorded graph or software WebGPU does
  not establish physical-device throughput.
- **Removal condition:** equivalent upstream WebGPU scoring and mask placement,
  or a change to the indexer contract that invalidates the current specialization.

## Compact pooled keys for single-sequence QSA

- `qwen4exp-compact-qsa-pool.patch` and
  `ggml-webgpu-qsa-compact-pool.patch` target llama.cpp
  `78ab1ed222410777bc1431254de47f2fae04428f`.
- `llama_context_params.qsa_compact_pool` is a context-creation
  opt-in and defaults to false. It applies to the default Qwen4Exp decoder
  with a single sequence, a non-unified cache, an F16 indexer, and ordered groups of
  four 128-element keys without SWA or a parent context. Callers should use
  it for append-only token input. Embedded or mixed input, or a batch with
  repeated or non-append positions, is rejected before scheduler reservation
  or cache updates. Sequence copies and per-sequence state restores are
  limited to sequence 0 in this layout.
- Upstream stores a raw key and a pooled slot for
  every cell even though one pooled key represents four cells. The existing
  layout remains available for arbitrary positions, media, and other
  contexts. The compact layout keeps every raw row, preserves pool and tail
  selection, and stores derived keys at the pool ordinal. It preserves the
  original host/file state row format and rebuilds the derived keys after
  restore. On-device state remains specific to its context.
- The compact layout preserves the direct long single-token WebGPU scorer's
  checked bindings and scheduling for both layouts. The shader consumes
  the existing row-stride argument. The source preparation records both
  patches where applicable. Context-parameter layout is generated from the
  prepared declaration by the usual ABI tool.
- Compare native logits, supported cache edits
  and state transfers, including with the original context layout. Verify
  provider admission, buffer limits, and fallback for both layouts. At a
  32,768-token capacity and a 128-token microbatch, Qwen4-35B-A3B uses
  104,944,640 bytes for the ten indexer layers, down from 167,772,160 bytes.
  Full host/file state copies use at most 1 MiB of temporary staging;
  existing partial checkpoints do not transfer the indexer cache.
  Command recording and native checks do not measure physical GPU timing.
- Remove these patches when upstream offers an equivalent compact layout with
  compatible state and direct scoring, or the indexer no longer uses this
  grouping. Recheck cache invalidation, dummy inputs, on-device state and
  the model graph after an upstream update.

## WebGPU distribution samples in GPU profiles

`ggml-webgpu-profile-distributions.patch` applies to the GPU-profile recipe
against b12973. It uses the map already required for timestamp results. Each
sample copies the producer's current buffer slice before the allocator can reuse
it. The provider scans those bytes locally and emits bounded
`webgpu_distribution_v1` lines through stderr.

An exact Q4_K K2048/M512/E256, top-eight prefill graph can sample up to four
distinct routing tensors per graph, with up to 3,364 bytes per sample. The output
contains the slot-count histogram with bins 0, 1, 2, 3, 4, 5–8, 9–16, 17–32,
33–64 and 65 or more. Ranked D256 single-query vector attention can sample one
broadcast F16 mask row at 16,384–32,768 keys per graph. It reports the visible
key count and the numbers of fully masked, mixed and fully visible tiles. The
provider rejects nonbinary masks and reports opportunities, copies, validated
samples, duplicates, budget drops and unavailable copies. It emits neither mask
values nor expert IDs. The host readback tail is at most 78,992 bytes.

The native recorder uses the provider's ordinary gathers and verifies the
copy-before-reuse order, one existing map for both sample kinds, and the
ordinary build's dispatch and map counts. The samples describe only eligible
WebGPU operations in the profiled graph. Remove the patch when equivalent
distribution samples become available from upstream or are no longer needed.

## Q8_0 projection tiling

- **Patches:** `ggml-webgpu-q8-long-k-narrow-prefill.patch`,
  `ggml-webgpu-q8-independent-short-projections.patch`,
  `ggml-webgpu-q8-wide-projection-prefill.patch`, and
  `ggml-webgpu-q8-hc-narrow-prefill-guarded.patch`.
- **Scope:** use the existing 32-row paired-half tile for contiguous
  K8192, M256 or M260 projections with 128 input columns. The K8192/M260
  tile also supports 33–96 input columns with default precision and no source
  scales. Use the existing 64-row paired-half tile for a contiguous
  K2048/M12288 projection with 128 input columns and at least 6 KiB of
  workgroup storage. For single-token
  K256/M8192 and K512/M2048 projections, use the independent subgroup matvec
  on devices with a fixed reported subgroup width of 16 or 32.
- **Behavior:** these routes use the original buffers and existing shader
  implementations. The 32-row tile keeps the row-group count, including the
  partial group at M260. When the last column tile is partial, its loader
  zero-fills the unused columns without reading them. The 64-row tile reuses
  the activation panel across twice as many output rows in each of 768
  workgroups. Unsupported shapes, resource limits and device configurations
  use the existing dispatch.
- **Validation:** the normal and GPU-profile provider tests check the
  selected pipeline, dispatch geometry, nonzero input offsets, and fallback
  conditions. Software WebGPU comparisons cover the selected prefill and
  decode shaders. Device and model throughput depend on the overall graph.
- **Removal condition:** upstream dispatch selection covers these shapes with
  equivalent performance and numerical behavior.

## BF16 projection tiling

- **Patches:** `ggml-webgpu-bf16-long-narrow-prefill.patch` and
  `ggml-webgpu-bf16-long-narrow-short-wide-decode.patch`.
- **Scope:** use the existing packed K64 tile for aligned BF16 K8192/M260
  with 16 to 128 input columns. The 64- and 128-column cases use the existing
  full-tile path. Aligned K2048/M64, K2048/M128, and K256/M8192 use the same
  tile for 33 to 128 columns.
  Use the paired independent shader on eligible single-token K8192/M260 and
  K256/M8192 projections with logical subgroup width 16 or 32.
- **Behavior:** the long decode shape keeps one four-row group per logical
  subgroup, including the final four rows. The short-K shape places multiple
  independent subgroups in each workgroup. Existing alignment, layout and
  resource checks apply. The packed tile keeps the established prefill input
  staging format. The added prefill cases check source rows and columns before
  loading an edge tile. Decode accumulates from BF16 weights in F32. Both
  routes reuse the original weight storage.
- **Validation:** both providers check the dispatch and fallback, including
  partial M and N tiles, nonzero input offsets, and resource or subgroup limits.
  Software WebGPU compares the selected shaders with the previous shader and
  independent numerical references.
- **Removal condition:** upstream selection covers the tested shapes and layouts
  with equivalent performance and numerical behavior.

## WebGPU placement and tiling for 256-expert projections

- **Patches:** `ggml-webgpu-indexed-256-expert-placement.patch`,
  `ggml-webgpu-indexed-256-expert-subgroups.patch`,
  `ggml-webgpu-indexed-q4-k-m64-prefill.patch`,
  `ggml-webgpu-indexed-q5-q6-m64-prefill.patch`,
  `ggml-webgpu-indexed-q4-k-few-columns.patch`,
  `ggml-webgpu-indexed-q4-k-m64-split.patch`,
  `ggml-webgpu-indexed-q4-k-t17-prefill.patch`,
  `ggml-webgpu-indexed-q6-packed-r8.patch`, and
  `ggml-webgpu-indexed-q4-packed-r8.patch`.
- **Placement:** allow the existing disjoint weight bindings for eligible
  K2048/M512 IQ4_XS, Q4_K and Q5_K and K512/M2048 Q4_K, Q5_K and Q6_K banks.
  A device with a 128 MiB storage binding limit can bind the original
  allocation in two ranges. Indices and weights keep their original layout.
  Models and devices continue to use the existing loader checks and allocation
  fallback.
- **Decode:** for these shapes and eight selections, use the existing
  independent matvec on eligible logical SG32 devices. Both one and two
  weight ranges are supported. The Q6_K down projection uses eight rows
  per subgroup with two weight ranges and fixed reported subgroup width 32,
  reusing the same activation values across the larger tile.
  The single-range Q4_K and Q6_K overlays against llama.cpp `78ab1ed` also use eight
  rows for one token when the F32 activation's binding-relative offset and row
  stride are 16-byte aligned. Q4_K also checks support for the WGSL packed 4x8
  integer feature. Both reuse the packed decoders and keep
  the subgroup slot and lane order for every row. They allocate no additional
  device buffers. Other single-range layouts retain the existing four-row
  or cooperative dispatch.
- **Prefill:** for Q4_K with one or two weight ranges, 61 to 128 tokens and eight selections,
  group 64 output rows with transposed half staging. The tile requires 12,560
  bytes of workgroup storage and aligned activations. It uses the existing
  route gather and adds no device buffers. The lower bound includes measured
  short prefill batches. Within the Q4_K tile, when the gather supplies one to
  four live columns, each lane computes a separate output row in the original
  K order. Larger groups use the existing rows-per-lane loop. Both paths use
  the same bindings, shared storage, weights, and half-precision arithmetic.
  The 64-row tile also covers 128-token Q5_K and Q6_K
  down projections with one or two ranges, using the original packed blocks
  and the same half-precision accumulation order. The Q4_K gate and up
  projections also use this tile at 17 and 35 tokens when the maximum workgroup
  dimension permits a single row of 1,088 or 2,048 workgroups, respectively.
  All these transposed shaders read descriptor lengths before masking unused
  tiles. Require the complete M64 dispatch to fit in one row. Smaller limits
  select the original indexed kernel with guarded descriptor loads.
  The Q4_K split uses the same two disjoint ranges and packed data as the
  existing split path.
  Other batches and explicit precision modes retain their existing dispatch.
- **Validation:** both providers exercise checked loader admission, binding
  offsets, independent and cooperative dispatch, the Q4_K tile geometry and
  fallback. Software WebGPU compares all six expert bank layouts and the
  split Q6_K eight-row tile with independent references. Tests of the 64-row
  prefill tile cover the short gate and up shapes, both token bounds, and both
  weight binding layouts. They cover full E256/T128 output parity and
  single-range timing comparisons at 61, 80
  and 128 tokens. The Q5_K and Q6_K down fixtures also cover two weight
  bindings at E256/T128, activation alignment and the shared-memory limit.
  The single-range Q4_K and Q6_K decode fixture verifies dispatch geometry and
  alignment and device-feature fallbacks. Software WebGPU replays the emitted packed variant
  with original expert IDs and real weight rows.
- **Removal condition:** upstream handles the same weight ranges and tiles with
  equivalent placement, numerical behavior, and performance.

## WebGPU Q8_0 expert prefill tiling

- **Patch:** `ggml-webgpu-indexed-q8-m64-prefill.patch` against llama.cpp b12973.
- **Scope:** use the existing indexed matrix shader with 64 output rows and a
  64-element K panel for K512/M2048 Q8_0 down projections. Require 256
  experts, eight selected slots, 128 tokens, contiguous F32 activations and
  results, an aligned single weight binding, default precision, WG64 and
  12,544 bytes of workgroup storage. The down projection reads eight
  activation columns per token.
- **Alternative:** retain the existing M32/K32 tile. This remains the fallback
  for Apple adapters, gate/up, smaller batches, other layouts, explicit precision
  and lower device limits. The wide tile uses the existing scalar decoder, ascending-K F16
  arithmetic, gather and buffer bindings. It adds no weight copies or scratch
  buffers. Upstream changes to the indexed geometry or accumulation order
  require revalidating the admission and numerical comparisons.
- **Validation:** native normal and GPU-profile recorders check down admission,
  Apple and gate/up fallback, and the unchanged dispatch parameters and bindings.
  Software WebGPU checks numerical parity using Q8_0 blocks from a
  Qwen4 projection in reduced single-binding fixtures. Full-bank comparisons
  in two physical Apple WebGPU runs matched numerically, with shorter times for
  M32/K32 in both run orders. Split bindings are outside that comparison.
- **Removal condition:** upstream selects equivalent tiles for the same shape
  with equivalent placement, numerical behavior and performance.

## Four-stream HC PRE/POST fusion

The narrow overlay `ggml-webgpu-hc-pre-post.patch`
adds WebGPU execution of existing gated PRE and identity POST operations for
contiguous F32 HC4 only. No graph rewrite or extra profile is introduced. The
no-patch option is the existing staged graph. See
[`webgpu-hc-pre-post.md`](../docs/webgpu-hc-pre-post.md) for scope, maintenance,
removal, continuous software-GPU validation and remaining physical-GPU/model
measurements. Local preparation, host tests and standalone numerical checks do
not establish target-device speed.

## Batched F32 single-row projection

`ggml-webgpu-f32-shared-weight-row.patch` stages one 2,048- or 2,560-element
weight row in 4 or 5 KiB of workgroup storage, respectively. Each lane processes
one input column and preserves the existing binary16 conversion and F32
accumulation order. This replaces the
repeated staging and barriers of the small-M register tile. No device buffer
or parameter layout changes are required.

The fast path covers 32 to 128 columns, contiguous single-matrix F32 tensors,
aligned input bindings and non-overlapping ranges under the default precision
policy. Other shapes and devices keep the existing matvec, register tile or
subgroup matrix route. Native tests check routing and binding boundaries.
Software WebGPU checks short and full prefill batches
with real weight rows and independent numerical references. Remove the overlay
when the upstream kernels cover this case with equivalent behavior.

## Single-token HC POST and grouped RMS normalization

`ggml-webgpu-hc-post-rms-single-token.patch` combines sigmoid, scatter scale,
identity HC POST, and grouped F32 RMS normalization with its learned weight.
It matches four 2,048-element streams for one token and preserves the raw
residual and normalized tensors as separate graph outputs. It uses a single
workgroup with 1,024 lanes and 16,400 bytes of workgroup storage. The activation
ranges must share one checked storage binding and the normalization weight
must have a separate binding. Storage barriers protect reuse of the injection
and residual ranges. Device limits, unrecognized layouts or graph boundaries,
and recoverable pipeline rejection leave the normalization separate.

`ggml-webgpu-hc-post-rms-batched-prefill.patch` extends the fusion to batches
of 16–128 tokens on the pinned b12973 source. One workgroup per token uses the
stock prefill RMS reduction order with 128 lanes and 2,064 bytes of workgroup
storage. Each output interval can overlap only inputs whose reads finish in
the same workgroup, and the raw and normalized outputs remain separate. The
prefill pipeline has its own cache entry. Neither the model graph nor the GPU
allocation is changed. The existing dispatch sequence remains the fallback
when the graph, buffers, or capabilities cannot support the fusion.

Native dispatch tests exercise exact and shifted residual aliases, binding
ranges, pipeline rejection, and replanning when new consumers appear during
pipeline creation. Local software WebGPU compares both outputs against the
four stock dispatches. Remove the patches and shader embedding when upstream
supports an equivalent fusion.

### Single-token HC POST injection

`ggml-webgpu-hc-post-injection.patch` extends b12986 in normal and GPU profile
builds. When the RMS fusion is unavailable, it can combine sigmoid, scale by
two and the identity residual update for one token with four 2,048-element F32
streams. It writes the same residual output and leaves normalization to its
existing path. The operands must fit in one checked storage binding. Workgroups
normally handle independent sections of a stream. When the residual output
overlaps the injection coefficients, a single workgroup stages the coefficients
before writing the output. An output overlapping the block or previous residual
uses the original dispatches.

The encoder retains the staged dispatches for observed intermediates, invalid
bindings and optional pipeline rejection. Native provider tests exercise the
binding ranges and selection across pipeline creation waits. The alternative is
to keep the existing sigmoid, scale and HC POST dispatches. Remove the overlay
when upstream combines these operations with equivalent arithmetic and storage
ordering.

## Q8_0 short-input matvec workgroups

- **Patch:** `ggml-webgpu-q8-short-workgroup.patch`.
- **Purpose:** choose the existing upstream workgroup specialization for
  guarded short-input matvecs. No model change is included.
- **Scope:** subgroup Q8_0 x F32 single-column matvecs with K <= 1024 and at least
  1024 output rows. Preserve other paths, WGSL, arithmetic, quantization, tiling
  and dispatch count. Include the workgroup in the pipeline cache identity.
- **Integration:** one checked shader-library header composed after HC; no
  modified vendor checkout or copied/modified shader implementation. The
  existing WebGPU profile switch is the only build switch.
- **No-patch alternative:** retain upstream's row-length policy with a 64-lane
  minimum. MMVQ keeps that policy. The separate single-block path retains
  the full workgroup on guard failure because smaller sizes signal eligibility
  to downstream specializations.
- **Coupling and validation:** the cache key/factory and the transitive shader
  contract are pinned. See [design and validation](../docs/webgpu-q8-short-workgroup.md).
  Software-GPU checks do not establish Mac/model speed or universal bit identity.
- **Removal condition:** upstream provides a suitable selection, the owner drops
  the goal, or target-device measurements reject the change. Remove preparation,
  CMake inputs, provenance and this exception together.

### Independent short Q8 projection

- **Patch** `ggml-webgpu-q8-independent-k640.patch`.
- **Scope** Admit the existing independent subgroup pipeline for the unbatched
  K640 × M2560 single-column Q8_0 projection with fixed subgroup width 16 or 32.
  Packed integer dot products, source overlap and fused epilogues keep their
  existing selection. The shader and quantized layout stay the same.
- **Validation and removal** Check the actual dispatch and long-K pipeline cache
  reuse in the normal and profile providers. Compare emitted shaders numerically
  before extending admission. Remove when upstream supplies equivalent selection
  or target-adapter timings reject it.

## Ordered expert-output sums

- Patch: `ggml-webgpu-moe-expert-sum.patch`.
- Scope: the owner's continuing Qwen acceleration and ordered expert-sum candidate.
- Replace only eligible complete F32 expert-output ADD chains with one dispatch.
- Preserve slot/order, staged fallback, backend ownership, disjoint aligned bindings.
- Alternative: retain upstream staged ADDs; no model pipeline or variant changes.
- Maintenance: pinned graph, allocator, fusion, scheduler and shader contracts.
- Tests, limits and removal: [ordered sums](../docs/webgpu-moe-expert-sum.md).

## Weighted expert-output sums

- **Patch** `ggml-webgpu-weighted-moe-sum.patch` extends ordered expert sums.
- **Scope** Fuse a complete packed F32 broadcast multiply, expert views and
  ordered ADD chain in one WebGPU dispatch. Each F32 product passes through
  workgroup memory to a different invocation before the slot-ordered sum.
  This keeps the rounded products observable across invocations and avoids
  relying on a shader compiler to leave an expression uncontracted.
- **Placement** The complete slice must produce only the final output.
  The checks cover direct and raw-view readers, storage ownership, workgroup
  limits and aligned binding overlap. Exact allocator reuse of the expert
  input stores the products back in the original range. Unsupported cases
  keep the usual multiply and the independent ordered-sum fusion.
- **Validation and removal** Check dispatch selection and fallback with the
  native provider and compare captured WGSL outputs, including cancellation.
  Remove when upstream provides equivalent fusion.

## Short Q4_K matvec workgroups

- **Patch:** `ggml-webgpu-q4-short-workgroup.patch`.
- **Scope:** choose an existing 32/64/128/256-lane subgroup workgroup for eligible Q4_K x F32 single-column ordinary and indexed matvecs with complete K blocks through 4096. Shape, subgroup, workgroup-limit, overlap and indexed-slot guards preserve the upstream 256-lane fallback elsewhere. WGSL arithmetic, quantization, output tiling and dispatch grid stay unchanged; existing pipeline keys include the selected width.
- **Integration:** apply after the other WebGPU host overlays to the checked build-tree shader library for every WebGPU profile. Review the upstream shader/host contracts; record the selected patch, input and final header identities. No shader file or upstream checkout is rewritten.
- **No-patch alternative:** retain the upstream fixed workgroup or wait for upstream shape-dependent selection.
- **Validation and limits:** source-bound factory and dispatcher tests exercise selection, cache keys and fallback. The opt-in standalone GPU fixture compares actual generated shaders with the upstream path and an independent CPU reference. These checks do not establish browser model quality or target-device performance.
- **Removal:** upstream supplies equivalent selection or the owner drops the optimization; remove its patch, preparation, build wiring, tests and provenance entry together.

## Fused WebGPU scale and unary operations

- **Patch:** `ggml-webgpu-scale-unary.patch`.
- **Scope:** fuse eligible contiguous F32 scale followed by SILU or sigmoid, with an optional final scale, into one dispatch. Admission checks graph usage, supported layout and binding ranges; unsupported or unsafe combinations retain upstream dispatches. The fusion preserves the operation order and does not change model construction.
- **Integration:** compose after existing WebGPU host overlays in every WebGPU profile, generating an isolated shader header and host helper. Reviewed graph, allocator, backend and upstream shader contracts, patch and final output identities are recorded. CPU profiles and upstream source are unchanged.
- **Validation and limits:** source-bound graph, allocator, dispatch and shader factory tests cover accepted and rejected graphs and fallback. Software GPU checks do not establish model quality or target-device speedup.
- **No-patch alternative:** use the existing separate dispatches or wait for upstream fusion.
- **Removal:** equivalent upstream fusion or withdrawal of the optimization; remove patch, preparation, build wiring, tests and provenance together.

## Fused WebGPU RMS normalization and scale

- **Patch:** `ggml-webgpu-rms-scale.patch`.
- **Scope:** fuse eligible F32 RMS normalization followed by scale into one dispatch, retaining upstream reduction and normalization before the scale. Existing RMS-multiply fusion keeps priority. If the following scale begins an eligible scale-unary-scale chain, RMS fusion declines so the existing three-operation fusion remains available; RMS-scale takes priority over the two-operation scale-unary case. Unsupported graphs, layouts and binding ranges retain upstream behavior.
- **Integration:** compose the checked host and shader overlays in every WebGPU profile. Embed the modified row-normalization shader separately so the canonical upstream shader remains authoritative for other paths. Review graph, allocator, shader and backend contracts and record the generated header identity. CPU profiles and upstream source are unchanged.
- **Validation and limits:** source-bound graph, allocator, alias and dispatch tests and 128 software WebGPU cases passed. These checks do not establish production model quality or target-device throughput.
- **No-patch alternative:** retain separate RMS and scale dispatches or wait for upstream fusion.
- **Removal:** equivalent upstream fusion or withdrawal of the optimization; remove patch, preparation, build wiring, tests and provenance together.

## Fused WebGPU F32 L2 clipping

- **Patch** `ggml-webgpu-l2-clip.patch`.
- **Scope** Fuse an eligible square, row sum, square root, epsilon addition, threshold fill, division, clamp and multiplication into one dispatch. Admission requires dense F32 tensors of shape `[128,24,T,1]`, `[128,8,T,1]` or `[16,24,T,1]` for `1 ≤ T ≤ 128`, the original vector as the final multiplication input, and the checked coefficients and clip bounds. The dispatch uses one workgroup per head and token. Graph output, use-count and graph-wide raw view checks protect observable intermediate values across scheduler slices. Overlapping binding ranges use the separate operations unless input and output have identical tensor offsets and layouts.
- **Integration** Normal and GPU-profiling WebGPU builds embed the same canonical shader. The patch uses the existing RMS-scale layout and binding helpers and the upstream `SUM_ROWS` reduction order for the populated lanes. GPU-profiling builds record the fused dispatch through the existing timestamp path. CPU builds do not apply the patch. The initial pin is llama.cpp `c212d25ad`. Review the graph view, allocator, `SUM_ROWS` and shader embedding contracts when updating it.
- **Validation and limits** Complete-provider tests exercise single-token and batched admission, actual dispatch encoding, exact allocation alias, and raw views crossing a graph slice. Linked Wasm64 software WebGPU checks compare output words with the separate operations, including authored exceptional values in the single-token tests. A 128-token synthetic GGML graph and an authored Inkling model with a five-token prompt both produced identical output words. Physical-device throughput and model quality remain unmeasured.
- **No-patch alternative** Keep the existing individual WebGPU dispatches until upstream provides equivalent fusion.
- **Removal** Remove the patch, shader preparation, and focused provider checks when upstream provides equivalent behavior or the optimization is retired.

## Fixed-subgroup Q8_0 matvec

- **Patch:** `ggml-webgpu-q8-subgroup-matvec.patch`.
- **Scope:** for guarded long-K Q8_0 x F32 single-column matvecs with a fixed reported subgroup size, assign output rows to independent subgroups in one workgroup. Preserve the pinned upstream Q8 decoder and accumulator; unsupported shapes, device limits and varying subgroup ranges use the existing path. No model-specific selection is added.
- **Integration:** compose after scale/unary fusion in the shared WebGPU header, emitting an isolated shader header using the pinned upstream include expander. Review upstream shader/host contracts and record the selected patch, shader inputs and final outputs. CPU profiles and upstream source are unchanged.
- **Partial subgroups:** even with a fixed reported width, a subgroup can be partial. Each active invocation covers additional logical lanes, preserving coverage without shared scratch; the full-packed path retains its previous calculation. Geometry probing and readback are test-only and add no production CPU readback.
- **Validation and limits:** native selector, cache-key and dispatcher contracts are separate from GPU arithmetic checks. Numerical comparisons must include partial geometries and the supported fixed subgroup widths, retain input/guard checks and report error against the canonical shader. Arithmetic and reduction order differ from the upstream baseline; production model quality and target-device speedup are not established.
- **No-patch alternative:** retain the existing matvec path or wait for equivalent upstream support.
- **Removal:** equivalent upstream implementation or withdrawal of the optimization; remove patch, preparation, build wiring, tests and provenance together.

## Fixed-subgroup indexed IQ3_S matvec

- **Patch:** `ggml-webgpu-iq3s-id-subgroup.patch`.
- **Scope:** assign rows of eligible single-token IQ3_S indexed matvecs to independent subgroups. Shape, strides, complete blocks, binding ranges, device limits and subgroup width are checked; unsupported cases retain the upstream path. The upstream quantization loaders and accumulator are reused, and selection is independent of model identity.
- **Integration:** compose the checked WebGPU host and shader overlays after the other WebGPU changes. Embed the dedicated shader with the pinned upstream include expander; retain canonical upstream shader sources for other paths. Upstream contracts require review; the applied patch and generated header identities are recorded. CPU profiles and upstream source are unchanged.
- **Partial subgroups:** even with a fixed reported width, a subgroup can be partial. Active invocations cover additional logical lanes; the full-packed path retains its previous calculation without extra shared scratch. Geometry probing and readback are test-only and add no production CPU readback.
- **Validation and limits:** source-bound selector, cache and dispatch checks and software GPU numerical fixtures cover accepted and rejected cases, including partial geometries at reported widths 32/64. A full-packed width 16 matched the previous subgroup shader bit for bit in the tested cases. Reduction order differs from the upstream baseline; production model quality and target-device speed are not established.
- **No-patch alternative:** retain the existing indexed matvec path or wait for upstream support.
- **Removal:** equivalent upstream support or withdrawal of the optimization; remove patch, preparation, build wiring, tests and provenance together.

## Lane-selected fields in indexed IQ3_S matvec

- **Patch:** `ggml-webgpu-iq3s-field-loads.patch`.
- **Scope:** replace only the existing independent indexed IQ3_S embedded shader. Each half-lane reads its selected qs word, and qh/sign/scale fields use their containing aligned word. Keep the 110-byte block representation, decoder arithmetic and addition order, partial-subgroup main, IDs, bindings, selector, cache key and fallback paths unchanged. Canonical templates and other quantization/ordinary/cooperative shaders are unchanged.
- **Integration:** append a source-bound stage after the original IQ3 stage. Patch only a private accumulator copy and regenerate the dedicated header with the pinned upstream emitter. Record the actual final compiled header in provenance. No additional runtime buffers, probes or synchronization are introduced.
- **Validation and limits:** actual factory output for logical widths 16/32/64 is source-bound. Synthetic numerical comparisons covered width16 full and reported-width32 partial execution, input updates, skipped IDs, binding ends and guards. Target-device performance, full hardware width32/64, Mac/Metal and complete-model quality/performance are not established. Source read-expression counts are not physical bandwidth measurements.
- **No-patch alternative:** retain the existing independent indexed matvec or wait for upstream equivalent field loads.
- **Removal:** upstream equivalent support, withdrawal of this optimization, or removal of its parent indexed IQ3 implementation; remove this stage, patch, build dependencies, tests and provenance together.

## Independent-subgroup indexed IQ4_NL and NVFP4 decode

- **Patch:** `ggml-webgpu-quantized-expert-subgroup-decode.patch`.
- **Scope:** use independent logical subgroups of 16 or 32 lanes for single-token IQ4_NL or NVFP4 indexed matvec with F32 activations, K1152 or K2304, M2304 and eight selected experts. Select by tensor shape, physical binding bounds and device limits. Preserve the existing IQ3_S scope and the canonical fallback.
- **Integration:** both WebGPU modes share the existing independent subgroup shader, quantization loaders and partial-subgroup arithmetic. This stage reuses its buffer and dispatch checks with the corresponding GGML block traits. The upstream revision and applied patch remain in the preparation receipt.
- **Validation and limits:** complete provider tests cover fixed and varying widths, boundary binding limits and unchanged IQ3_S selection. Software WebGPU replay of representative packed tensors covers the two K sizes and fixed widths. Independent reductions change F32 addition order. Physical-device throughput and model-level quality require measurement.
- **No-patch alternative:** retain the existing cooperative indexed decode path.
- **Removal:** upstream equivalent support or withdrawal of the optimization. Remove this stage, tests and provenance together.

## Independent subgroups for short IQ4_NL and Q5_1 down projections

- **Patch** `ggml-webgpu-short-expert-subgroups.patch` against llama.cpp
  `7dca4a8daa`. Apply after the general indexed subgroup and binding overlays.
- **Scope** Use independent logical subgroups of width 16 or 32 with K640,
  M2560, 512 experts and ten per-slot F32 inputs and outputs for one token.
  Reuse existing lower-bound, stride, binding and dispatch checks. The
  single weight binding covers 450 MiB for IQ4_NL or 600 MiB for Q5_1,
  plus its alignment prefix.
- **Contract** Each subgroup computes four rows with the existing IQ4_NL or
  Q5_1 packed decoder and F32 accumulation. It handles smaller actual
  subgroups with the existing virtual-lane loop. The F32 reduction order
  changes. Weight layout, buffer allocation and input/output offsets follow
  the existing encoder contract.
- **Alternative** Use the cooperative indexed matvec with a shared reduction.
- **Validation and removal** Check full-bank selection and fallback on fixed
  and variable widths and replay generated code with packed fixtures,
  per-slot activations and two-dimensional grids. Physical-device throughput
  requires measurement. Remove when upstream provides equivalent geometry
  and binding checks.

## Eight rows per subgroup for short expert down projections

- `ggml-webgpu-short-expert-packets.patch` extends the independent indexed
  kernel at llama.cpp `7dca4a8daa`. At K640/M2560 with 512 experts and ten
  per-slot inputs, one logical subgroup reuses each activation packet for
  eight rows. Both normal and GPU profile builds use the same logic.
- IQ4_NL keeps the existing packed weight decoder. Q5_1 uses two aligned
  F32 vectors for eight activations and reads scale and minimum from the
  same packed word, using `ggml-webgpu-short-expert-q5-packet-accumulator.patch`
  on the indexed accumulator template. The input prefix and slot stride
  must align to 16 bytes for Q5_1. Existing admission bounds, virtual-lane
  handling and F32 accumulation order are preserved. No GPU allocation is added.
- Native provider contracts cover full-bank encoding, both logical widths,
  a padded two-dimensional grid and the Q5_1 alignment fallback. Software
  WebGPU replays compare numerical results and timing. Remove when upstream
  provides equivalent short expert decode.

## Packed activation reads for ordinary Q4_K matvecs

- `ggml-webgpu-q4-k-packet-matvec.patch` applies to the existing fixed-width
  subgroup path at llama.cpp `7dca4a8daa`. Single-batch F32 activation
  packets aligned to 16 bytes serve eight output rows per subgroup.
- The selected K/M projections are 5120/17408 and 17408/5120 at fixed
  width 16 or 32, 19968/6656 at width 32, and 4096/6656 at width 16.
  Existing subgroup, binding and overlap checks remain in force.
- Read activation vectors and packed coefficients directly, compute
  activation sums once per packet, and preserve the per-lane F32
  addition order and subgroup reduction. GPU buffer allocations stay
  the same. Scalar, MMVQ, epilogue and requested-width paths are unchanged.
- Native provider fixtures cover selection, dispatch, cache reuse and
  alignment fallback. Software WebGPU checks the emitted shaders.
  Remove when upstream covers the same projections.

## Packed coefficient decode for independent NVFP4 matvecs

- **Patch** `ggml-webgpu-indexed-nvfp4-packed-decode.patch` against llama.cpp
  `c212d25ad`.
- **Scope** Use packed E2M1 coefficient magnitudes and branchless UE4M3 scale
  decoding in the existing independent indexed NVFP4 matvec. Apply the patch
  to that shader family's private accumulator input.
- **Contract** Preserve the packed weight bytes, scale rules for all byte
  values, per-lane accumulation order, subgroup reduction, and tensor
  bindings. Selection, workgroup layout, and resource allocation are shared
  with the previous kernel. The cooperative and dense paths keep the
  canonical accumulator.
- **Validation** Compare the emitted shaders on real NVFP4 weight slices and
  exhaustively check coefficient and scale decoding. Software GPU timings
  cover the isolated gate/up and down projections. Target-device and
  model-wide throughput depend on the rest of the decode graph.
- **Removal** Use the upstream accumulator once it provides equivalent
  decoding and performance. Review the E2M1 and UE4M3 tables on upstream updates.

## Indexed vector attention mask and block fusion

- **Patch** `ggml-webgpu-indexed-mask-block-fusion.patch` against llama.cpp
  `c212d25ad`. It applies after `ggml-webgpu-indexed-half-flash.patch`.
- **Scope** Write the rounded F16 mask and the vector Flash Attention block
  states in the same WebGPU dispatch. Select it for one query per stream with
  complete 32-cell tiles. Other mask layouts and tile sizes use their original
  dispatches.
- **Contract** Reuse the allocated mask and block ranges and the existing
  split and reduction shaders. Use the original block classifier's per-cell
  clamp and reduction order. Source preparation embeds the original and fused
  producers for both normal and profiling builds.
- **Validation** The provider recorder checks dispatch count, fallback and the
  block scratch bindings. Software WebGPU compares the two outputs with the
  separate passes for four context lengths and exercises non-finite mask
  input, multiple streams and a two-dimensional dispatch. A small Inkling
  fixture compares logits, generated tokens and saved state through the
  Wasm64 ABI. Measure model-wide throughput on target devices separately.
- **Alternative** Keep the separate producer and mask classifier. The upstream
  shader API has no option to combine these passes. Remove this patch when
  upstream provides equivalent dispatch and numerical behavior.

## Vectorized F32 row RMS normalization

- **Patch** `ggml-webgpu-rms-norm-vec4.patch` against llama.cpp `c212d25ad`.
  Source preparation embeds the patched row shader after RMS/SCALE support.
- **Scope** Use four consecutive F32 elements per lane for aligned RMS
  normalization with at least eight rows or 4,096 columns. The same shader
  supports the existing affine epilogue. Unaligned layouts, smaller
  dispatches, other norm operations and reduced device limits select the
  scalar implementation.
- **Contract** The 32 physical invocations preserve the element assignment,
  accumulation order and reduction tree of the scalar 128-lane variant.
  The vector shader uses the existing storage bindings, dispatch grid and
  graph allocations.
- **Validation** The provider recorder exercises aligned and shifted views,
  padded rows, in-place writes, affine fusion and the scalar fallback.
  Software WebGPU compares numerical outputs and times individual kernels.
  A small Inkling fixture compares logits, tokens and saved state through
  the Wasm64 ABI. Physical-device throughput depends on the workload.
- **Alternative** Retain the scalar input and output path. Upstream exposes no
  setting for this layout. Remove the patch when upstream ships equivalent
  vectorized normalization and numerical behavior.

## Paired RMS normalization and concatenation

- **Patch** `ggml-webgpu-rms-concat.patch` against llama.cpp `c212d25ad`.
  It reuses the vector RMS shader and follows `ggml-webgpu-rms-norm-vec4.patch`.
- **Scope** Fuse two F32 RMS results with their column-wise concat when
  the rows have equal widths, both intermediate values are private, and
  the two source ranges and output are disjoint on WebGPU. A metadata-only
  row view may precede the second RMS. Other graphs select their individual
  operators.
- **Contract** Each workgroup normalizes one half of a row with the existing
  RMS reduction order and writes to its region of the concat output. The
  two epsilons are independent. Use the graph allocation for all bindings.
- **Validation** The recorder covers graph allocations, source views, a
  two-dimensional grid, alignment, exposed and viewed intermediates, and
  shared source ranges. Software WebGPU compares output and timings, and
  the small Inkling fixture compares logits, tokens and saved state through
  Wasm64. Physical-device throughput depends on the workload.
- **Alternative** Keep the three existing operators. Upstream exposes no
  fused variant for this graph. Remove the patch when upstream provides an
  equivalent fusion with the same numerical behavior.

## Softmax for single-workgroup depth scores

- **Patch** `ggml-webgpu-depth-score-softmax.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Fuse a private K2304 F32 matvec with a scaled, unmasked softmax
  at depth 2–4 and 1, 3, or 4 query rows. Require one batch item,
  default matvec precision and disjoint storage binding ranges.
- **Contract** Preserve the vec4 accumulation and its workgroup or subgroup
  reduction. Store the intermediate scores in workgroup memory and apply
  the final two levels of the stock softmax reduction tree. Keep the
  graph allocation and avoid extra GPU buffers.
- **Validation and removal** Check production dispatch, physical ranges,
  visible intermediate and device-limit fallbacks. Compare the emitted
  outputs with the separate operators and an independent dot and softmax.
  Remove when upstream has an equivalent fused epilogue.

## Paired-row concatenation before RMS normalization

- **Patch** `ggml-webgpu-concat-rms.patch` against llama.cpp `07ba74babd`.
  It reuses the earlier paired RMS kernel and its range checks.
- **Scope** Normalize the rows of an axis-1 F32 concat of two equal
  single-row tensors per batch item. The concat is private, the next
  consumer reshapes the result, and vector offsets and strides must fit the
  device's physical binding ranges without overlap.
- **Contract** Each workgroup reads one original row and writes the
  matching output row with the existing RMS reduction order. Preserve
  graph allocation and leave the existing RMS epilogues available for
  other consumers. The fusion needs no extra GPU buffers.
- **Validation and removal** Verify actual dispatch with packed and
  strided inputs and compare the emitted kernels to the two stock
  operations. Retain the individual operators for unsupported layouts.
  Remove when upstream provides equivalent paired-row normalization.

## Shared packed words in subgroup and indexed Q8_0 matvecs

- **Patch** `ggml-webgpu-q8-decode-paired-words.patch` against llama.cpp
  `c212d25ad`. The Q8 subgroup shader and both indexed matvec shaders
  enable the paired accumulator. Source preparation applies the indexed
  accumulator patches after preparing the shared accumulator.
- **Scope** Load the two neighboring packed integers together for each four-lane
  Q8_0 block. A pair starting on a half-word boundary uses three underlying
  words with one shared middle word. An aligned pair reads within its two
  words. Both use the existing half scale and eight F32 products per lane.
- **Contract** The shader uses the existing quantized weight layout, bindings,
  lane mapping and reductions. The variant also covers the existing fused Q8
  gate where that factory selects the independent kernel. The short cooperative
  variant also enables the paired loader.
- **Validation** Software WebGPU compares output bits and a Float64 reference
  for the main shapes and for odd block counts, a row tail and longer vectors.
  Indexed cases exercise broadcast and per-slot inputs with repeated and
  skipped experts. The normal Wasm64 ABI exercises views and broadcast
  batches. Whole-model throughput depends on the adapter and workload.
- **Alternative** Use the canonical per-integer unaligned loads. Re-audit the
  patch when upstream changes Q8_0 block size or divides the block differently
  across lanes. Remove it when upstream provides equivalent loading.

## Single-block lanes in cooperative Q8_0 matvecs

- **Patch** `ggml-webgpu-q8-short-decode.patch` against llama.cpp `c212d25ad`.
- **Scope** The reduced-workgroup Q8_0 × F32 single-column variant visits at
  most one 32-value block per lane. Process it directly and use the paired
  weight loader. Preserve the weight layout, workgroup geometry, arithmetic
  and subgroup reduction. The variant has its own cache identity, so forced
  profile workgroups and generic matvecs can still use the full block loop.
- **Validation** Compare paired software WebGPU runs on Flash Next weight
  slices and use the real provider factory to check cache identity and the
  short-workgroup bound. Software timings cover the isolated matvec.
- **Alternative and removal** Use the existing cooperative loop. Re-audit the
  workgroup bound if upstream changes lane assignment, and remove the patch
  when upstream specializes this case.

## Short Q5_1 / IQ4_NL expert matvec workgroups

- Patch: `ggml-webgpu-expert-short-workgroup.patch`.
- Scope: the continuing user-authorized Qwen speed investigation, following the
  separately reported expert-down experiment. Reuse upstream `WG_SIZE` for a
  guarded 128-lane single-token path; no new shader, model graph or quantization.
- No-patch alternative: keep upstream's fixed 256-lane path. There is no public
  upstream setting for shape-dependent workgroup selection. This avoids the
  maintenance cost but keeps lanes without input work in the measured K=640 path.
- Coupling: two narrow C++ changes (factory/cache and subgroup-limit forwarding),
  pinned to llama.cpp `620d2225cc436ab0b001e3200e590e3b286ef9ab`. The selected-slot
  shader, lane mapping, reduction, preprocessor and composed source are checked.
  Existing HC/Q8/expert-sum composition ordering is explicit, not bypassed.
- Limits and validation: see `docs/webgpu-expert-short-workgroup.md`. Retain the
  unchanged 256-lane fallback for all unreviewed shapes, types and device limits.
  Software-adapter correctness/timing does not establish real-model Mac speed.
- Removal condition: upstream supplies equivalent guarded selection, or the user
  chooses to drop it; remove preparation, cache field if no longer needed,
  build/provenance plumbing and tests together, leaving other overlays independent.


## Fused WebGPU SSM convolution and SiLU

- **Patch:** `ggml-webgpu-ssm-conv-silu.patch`.
- **Span limit** On llama.cpp `79513e8f`, check each tensor and backing view root in both host `size_t` bytes and WGSL `u32` words. The transfer contract covers padded strides at both limits.
- **Scope:** fuse only eligible adjacent F32 SSM_CONV/UNARY-SILU graphs with one use of the convolution result. Preserve canonical scalar/vec4 dot arithmetic, the SiLU expression and existing single-token workgroup specialization. No model graph or CPU behavior changes.
- **Safety and integration:** compose after the other checked WebGPU overlays, for existing WebGPU profiles. Preserve intermediate observers, outputs and callback graph slices through shared fusion checks; validate shapes, u32/grid/device bounds, view roots, buffer ownership and disjoint payload/aligned bindings. The final SiLU may reuse the unused convolution allocation. A dedicated embedded shader keeps canonical sources unchanged; profiling uses only the existing optional profile.
- **No-patch alternative:** retain the existing separate dispatches or wait for upstream fusion. There is no existing runtime setting for this epilogue.
- **Maintenance and validation:** review the graph, allocator, backend, shader and generator contracts, and record the selected patch and output identities. Source-bound native tests exercise graph admission, actual allocator reuse, runtime bindings, dispatch, cache variants and both profile syntax configurations. These tests do not establish browser/model quality or target-device speed.
- **Removal:** upstream implements equivalent guarded fusion or the owner withdraws it; remove the patch, preparation, build wiring, tests and provenance entry together.


## WebGPU MoE sparse columns

- **Patch:** `ggml-webgpu-moe-sparse-columns.patch`. Applied after the inactive column groups and NVFP4 accumulator patches.
- **Scope:** Indexed IQ3_S and IQ4_NL matrix multiplication with scalar F32 input. For tiles of up to eight active columns, each participating lane accumulates one column. Larger tiles use the original grouped assignment.
- **Contract:** Keep the gather metadata, WebGPU bindings, uniform layout, dispatch dimensions, and F16 accumulation order for each output. The existing pipeline key covers weight type, input type and vectorization. The separate indexed single-token kernel keeps its existing selection.
- **Validation and limits:** Compare emitted normal and profile shaders and run numerical and timing comparisons for sparse, mixed and full tiles. Software tests cover authored routing and do not establish end-to-end prefill latency.
- **Removal:** Remove when upstream provides an equivalent sparse tile, or revisit the patch when the indexed matrix tile shape or gather contract changes.

## WebGPU MoE matrix inactive column groups

- **Patch:** `ggml-webgpu-moe-group-skip.patch`.
- **Scope:** skip only matrix register-tile calculation for a local
  four-column group whose first column is outside the gathered tile. Retain the
  fixed column loop and its final partial group; do not change shared loads,
  workgroup barriers, parameters, routing/gather, tiling, grid or final stores.
  No early workgroup return, matvec, CPU or model-specific behavior changes.
- **Integration:** compose after the SSM convolution/SiLU stage. Copy the pinned
  upstream matrix shader into an isolated work tree, apply the one-line guard,
  and use the upstream include expander/emitter for one dedicated header. Only
  the matrix factory selects that symbol; the canonical full shader header,
  gather and selected-slot matvec shaders remain authoritative upstream.
- **Alternatives:** retain upstream padding work or wait for equivalent upstream
  handling. Dynamic column-loop bounds and per-column guards remain unselected;
  they can change code generation and regress fully occupied tiles.
- **Validation and maintenance:** review host/gather/shader contracts; record
  the selected patch, expanded embedding and final outputs. Tests exercise normal preparation,
  actual factory/preprocessor and cache behavior, canonical byte comparisons and
  both profile syntax configurations. Opt-in synthetic GPU checks compare every
  output byte with canonical shaders and verify routing metadata, guards and
  immutable inputs. Software-adapter results do not establish Mac/model speed.
- **Removal:** upstream provides equivalent inactive-group handling, or the owner
  withdraws it; remove the patch, preparation, dedicated embedding, build wiring,
  tests and provenance entry together.

## WebGPU NVFP4 expert matrix accumulator precision

- **Patch:** `ggml-webgpu-nvfp4-expert-accumulation.patch`.
- **Upstream:** introduced against llama.cpp `c212d25ad`.
- **Scope:** the WebGPU expert matrix shader uses F32 products and accumulators
  when an NVFP4 operation requests a BF16 or F32 accumulator. F16 accumulation
  can overflow before the graph applies its weight scale. Shared staging,
  tensor storage and the single-token expert matvec keep their existing layouts.
- **Integration:** apply in ordinary and profiling WebGPU builds, extending the
  existing derived expert matrix shader and separating its pipeline cache keys
  by accumulator precision. The default shader keeps its F16 arithmetic.
- **Alternative:** defer to upstream precision support or use a backend that
  honors the requested range for this model.
- **Validation and maintenance:** exercise the provider's precision selection
  and cache reuse, and compare a synthetic NVFP4 graph against scalar results
  on a software WebGPU adapter. Recheck the GGML precision contract and
  expert matrix paths when rebasing.
- **Removal:** remove the patch and its test when the upstream WebGPU shader
  honors the NVFP4 accumulator request in the derived matrix path.

## Fused WebGPU gather normalization tail

- **Patch:** `ggml-webgpu-router-tail.patch`.
- **Span limit** On llama.cpp `79513e8f`, check each tensor and backing view root in both host `size_t` bytes and WGSL `u32` words. The transfer contract covers padded strides at both limits.
- **Scope:** generic F32 GET_ROWS/RESHAPE/SUM_ROWS/CLAMP/DIV/RESHAPE fusion. Preserve the selected IDs, original maximum-workgroup reduction tree, clamp and direct division. No softmax, sorting, quantization or model-specific behavior changes.
- **Aliasing:** disjoint bindings use three storage buffers. Only one-token, one-workgroup execution may merge overlapping probability/output ranges into one storage binding; all selected loads precede a uniform storage barrier and every store. IDs stay disjoint from the full union. Multi-token overlap retains the existing staged path, with no extra model scratch or weight copy.
- **Integration:** compose near the end of the ordinary WebGPU source preparation, before host assembly and the optional profile-only Q8 diagnostic. Emit only dedicated helper/shader headers. CPU profiles and the base bindings/schema remain unchanged.
- **Coupling:** review the six-node graph and view/use-count contracts, allocator behavior, typed buffers/device limits, WGSL sources and upstream generator. Record the selected host/header inputs, patch and final outputs. Reject intermediate OUTPUT/side users, unsupported views, callback subgraphs and invalid or overlapping ranges before pipeline creation.
- **No-patch alternative:** retain the four staged dispatches or wait for equivalent upstream graph fusion.
- **Validation and limits:** actual-ggml graph/allocator and complete-source dispatcher/factory tests, normal/profile syntax checks and synthetic software-GPU byte comparisons cover the guarded paths. These do not establish target-device speed or full-model quality. See `../../tests/runtimes/llama_cpp/webgpu-router-tail/README.md`.
- **Removal:** remove the stage when upstream provides equivalent ordered gather normalization and alias handling, or the owner drops the optimization.

## WebGPU router epsilon normalization

- **Patch:** `ggml-webgpu-router-tail-epsilon.patch`, introduced against llama.cpp `c212d25ad`.
- **Scope:** admit `SCALE(1, 1e-20)` as the denominator of the existing F32 gather normalization fusion. The workgroup reads the same ordered IDs, reduces the gathered weights with the same tree as `SUM_ROWS`, adds the epsilon and divides directly. Both the disjoint and single-token overlapping variants use separate pipeline keys for epsilon and clamp.
- **Integration:** apply after the gather normalization tail in normal and profiling builds. The existing shader emission list generates both variants from the updated WGSL. The graph, tensor, view and binding guards of the existing fusion still apply.
- **No-patch alternative:** execute the original gather, reduction, scale and division as four dispatches.
- **Validation and maintenance:** the complete-provider test exercises both allocation layouts, clamp and epsilon pipeline selection, uploaded epsilon parameters, and fallback for an exposed denominator or different SCALE parameters. The initial software WebGPU comparison checked sorted IDs and normalized weights for tiny denominators, cancellation and nonfinite values. Confirm the SCALE parameter order and reduction tree at an upstream update. Isolated comparison does not establish target model throughput.
- **Removal:** remove this stage when upstream fuses the ordered gather with epsilon normalization while preserving the existing alias contract.

## Raw-view readers of fused convolution and router intermediates

The `ggml-webgpu-conv-router-view-sources.patch` stage protects intermediates whose storage is observed through a raw GGML view. The upstream fusion check counts `src` edges, while `ggml_view_tensor` can expose a storage root through `view_src` alone. A scheduler slice can omit the reader while sharing the original graph visit set. The convolution and router encoders reuse the existing lazy index of those readers and leave the original dispatches in place when a discarded tensor remains observable. A raw view of the final result continues to observe storage written by the fusion.

Apply the stage in ordinary and profiling builds after the shared encoder and fusion view index are installed. The native complete-provider cases cover clamp and epsilon routing, short-convolution residuals, single-token and batched convolution with SiLU, and readers outside the encoded slice. The recurrent copy still writes the full concatenation and the persistent cell. Remove the stage when upstream reports these readers in fusion admission or the corresponding fusions are removed.

## WebGPU single-token short convolution and state store

- **Patch:** `ggml-webgpu-short-conv.patch`, introduced against llama.cpp `c212d25ad`.
- **Scope:** fuse four-tap F32 `SSM_CONV → RESHAPE → ADD → SCALE` into one dispatch for a single token and sequence. Preserve the tap order and evaluate the residual and scale in their original order. A separate fusion materializes `CONCAT` and writes the usual three-column recurrent state copy in one dispatch using raw 32-bit loads and stores.
- **Admission:** the epilogue accepts disjoint tensors and exact per-channel residual/output reuse. State fusion normally uses four disjoint aligned binding ranges and keeps both destinations visible. `ggml-webgpu-short-conv-state-alias.patch` also admits an exact recurrent-cache alias introduced by direct state reads in llama.cpp `7dca4a8daa`. It uses one shared state binding when source and destination are views of the same root and byte range. Each invocation owns one channel and reads each tap before overwriting it. Other binding ranges must remain disjoint. Graph closure still protects observed intermediates and side consumers. Dynamic taps, rollback `SET_ROWS`, multi-token shapes and unsupported layouts retain their existing state update.
- **Packed activations:** `ggml-webgpu-short-conv-activation-prefix.patch` admits a contiguous, zero-offset activation prefix of a wider F32 vector. The activation binding ends at the last convolution channel. Its actual buffer and address must match the view, and the same graph and overlap checks apply.
- **Convolution, SiLU and state update:** `ggml-webgpu-short-conv-state-silu.patch` fuses a four-tap single-token convolution with its in-place state update and SiLU. It admits only metadata and empty operations between the state update and convolution, requires exclusive use of the eliminated intermediates, and verifies the persistent state alias and disjoint GPU bindings. The fusion avoids reading and writing a temporary convolution history within the existing graph allocation.
- **Query and key normalization:** `ggml-webgpu-short-conv-qk-norm.patch` extends this fusion on b12986 in normal and GPU profile builds when both disjoint 16-by-128 F32 slices are immediately normalized and scaled. Each workgroup retains the convolution results for one head and applies the existing vec4 RMS reduction and scale without rereading the result. It also writes the full SiLU output for other readers. The encoder requires disjoint aligned input and output bindings and rechecks them after scoped pipeline creation. Other layouts and rejected pipelines keep the existing dispatches. Provider tests verify selection, aliases, and fallback. Software WebGPU replay verifies the raw output, both normalized slices, and recurrent state. Remove when upstream combines these operations with equivalent arithmetic and state handling.
- **Guarded state updates** On llama.cpp `79513e8f` the short-convolution and Q/K patches also support a private recurrent row during Qwen4 guarded capture on fixed SG32 Apple devices. The ordinary in-place shader cannot write the candidate history without changing the parent. Require separate complete sibling rows of 8,192 channels with matching binding offsets and seven disjoint storage bindings. The extra optional pipeline writes all three historical taps into the candidate row and follows the ordinary fused normalization order. This removes three launches per eligible layer. Retain the previous separate launches for other graphs, unsupported bindings or rejected pipelines. Native transfer tests check both shader variants, cache isolation, alias rejection and fallback. Verify accepted and rejected windows, full logits, resumed state and the next token on an eligible adapter. Remove this specialization when the upstream path combines these operations with equivalent arithmetic and isolated history.
- **Integration:** compose in normal and profiling builds, emitting the WGSL sources through the upstream generator. The state-aware SiLU shaders declare their storage bindings as `read_write` throughout because the scheduler can place disjoint input and output ranges in the same GPUBuffer. The shaders still read the activation and filter without changing their contents. The existing convolution/SiLU fusion remains available when the state-aware paths do not match.
- **No-patch alternative:** retain the staged convolution, residual math and recurrent copy.
- **Validation and maintenance:** complete-provider cases cover both widths and allocation layouts, independent selection of the two fusions, observed intermediates and overlapping bindings. All 28 llvmpipe fixture pairs matched bit-for-bit for outputs and recurrent state. The fused source retains the F32 operation order, and adapter compilers can reassociate expressions across the former dispatch boundaries. These checks do not establish physical-device model throughput. Recheck the GGML copy destination view, the four-tap expression and the storage access modes when updating upstream.
- **Removal:** remove this stage when upstream provides equivalent convolution and recurrent-state fusion, or the owner drops the optimization.

## Fused recurrent state updates and convolution gates

- **Patch** `ggml-webgpu-lfm-short-conv.patch` against `07ba74babd`, after
  the existing short-convolution and SiLU overlays.
- **Scope** Extend the single-token, single-sequence state store to three
  and seven taps. Separately fuse an F32 convolution with an immediately
  adjacent same-shape gate multiplication. The gate may have padded
  strides between its tokens or sequences. Both fusions use one dispatch.
- **Contract** Keep the complete concatenation and its recurrent state
  write. The gate fusion preserves the original convolution tap order,
  retains the usual one-token and eight-token workgroups, and rejects a
  live convolution result or overlapping storage bindings. Each variant
  uses the same storage access mode across all bound ranges, including
  ranges sharing a backing GPUBuffer. No additional GPU scratch is needed.
- **Validation and removal** Exercise tail channels, multiple sequences,
  shared allocations, raw views, cache keys, and resource limits. Remove
  once equivalent guarded state updates and gates are available upstream.

## Profile-only Q8 kernel diagnostic

- **Patch:** `ggml-webgpu-q8-diagnostic.patch`.
- **Scope:** only `GGML_WEBGPU_GPU_PROFILE` builds add a versioned typed registry provider, fixed-width bridge, separate generated extension schema and explicit Q8 variants. AUTO preserves real production selection; forced variants never replace normal selection. No model data or host application policy is added.
- **No-patch alternative:** compare separate immutable artifacts or defer the diagnostic; neither supplies explicit same-device/same-buffer selection in one runtime.
- **Safety:** bounded contiguous, non-view Q8_0/F32/F32 single-vector tensors, checked physical/logical bindings and device/grid limits; reject unsupported requests before enqueue. PREPARE creates pipelines and records actual processed-WGSL SHA-256; EXECUTE only looks up prepared keys. Same-context operation guards span pipeline and profile-map suspension. Borrowed tensors are not retained; existing bind-group buffer references follow their generation cleanup contract. Hosts serialize all calls and destroy a poisoned runtime after unexpected rejection rather than freeing pending resources.
- **Integration:** apply a final profile-only stage after the other overlays. Normal final source and common generated ABI remain byte-identical. Pin upstream factory/decoder/submit contracts, patch, stage outputs, bridge contract and the owned public-domain SHA-256 header and its attribution. Separate extension records use generated native layout queries and a compiled schema fingerprint; absent exports remain optional for older artifacts.
- **Validation and limits:** focused source-bound native tests cover the ABI, cache, shader identity, dispatch, lifetime and guarded fallback; these do not establish real-device speed or model quality. Only the existing profiler supplies GPU timestamps.
- **Removal:** when upstream provides an equivalent optional diagnostic or the owner withdraws it, remove its profile stage, bridge, schema generator, build/provenance wiring and tests together.

## Unary pipeline cache reuse

- **Patch:** `ggml-webgpu-unary-parameter-cache.patch`.
- **Scope:** Read the triangular mode from `op_params[0]` only for `GGML_OP_TRI`, whose WGSL depends on that mode. Clamp bounds and fill values remain uniforms and can reuse their existing pipelines.
- **Integration:** Apply the shader-library stage in the normal and GPU-profile recipes. Binding layout and shader arithmetic are unchanged.
- **Validation:** Native provider cases verify reuse for different clamp and fill values, distinct upper and lower triangular shaders, and uploads of each value. These cases establish cache behavior.
- **Removal:** Remove the stage and its tests when upstream keys unary shaders by their compile-time variants.

## Synchronous host dispatch assembly

- **Patch:** `ggml-webgpu-host-encode-assembly.patch`.
- **Scope:** reduce temporary owning copies in the existing single/multi WebGPU builders. No new ABI, graph rewrite, kernel, selector, profile or host-application policy.
- **No-patch alternative:** keep the current builders and their temporary allocations; the existing exact bind-group cache already avoids warm creation calls. This change does not improve cache hit rate.
- **Contract:** a stack view borrows single-op parameters, entries and pipeline only until synchronous staging/encoding finishes. Cache and queued command ownership remain unchanged. Profile results retain owning pipeline names. Reserve temporary vectors within the existing arena slot bound and retain original parameter padding, binding key, upload/dispatch order and batch boundaries.
- **Caller observation:** the internal single builder takes const references. Moving named vectors into it no longer empties them. Every current caller returns immediately or only records the fused operation count before returning; none reads the vectors afterward. Recheck those call sites on upstream updates.
- **Integration:** append a checked source stage after router-tail and before the optional profile diagnostic. Review upstream contracts and record the composed input, patch and output. No shader/header or common ABI changes.
- **Validation and limits:** complete-source native tests observe bounded warm allocations and existing cache, queue, free and failure behavior. Normal and diagnostic providers compile the complete final source. Native mock allocations are not browser/GPU timings and do not establish model throughput or target-device improvement.
- **Removal condition:** remove the stage, provenance/build wiring and tests when upstream provides equivalent synchronous assembly without the copies, or the owner drops the optimization.

## Matrix dispatch assembly at the call sites

- **Patch** `ggml-webgpu-matmul-host-dispatch.patch`.
- **Scope** Submit ordinary single-dispatch matrix products through the existing synchronous builder. Reserve and move the two dispatch descriptions for MMVQ and indexed prefill. Borrow indexed matvec pipelines from the insertion-only cache during encoding.
- **No-patch alternative** Keep the existing temporary dispatch descriptions and pipeline copies.
- **Contract** Keep uniform layout, bindings, shader selection, direct and indirect dispatch order, and synchronous ownership transfer. The profiling result owns its pipeline names. Indexed matvec cache insertions and rehashes preserve borrowed references.
- **Integration** Apply the same host and shader-library stage after the normal and GPU-profile recipes compose their dispatch paths.
- **Validation** Complete native providers exercise the warm allocation bound, uniform uploads, indexed pipeline lifetime and existing direct/indirect routes in both modes. CPU recorder timing covers warm encoding only.
- **Removal** Remove the stage and its tests when upstream provides equivalent call-site assembly and cached pipeline ownership.

## Bounded storage for a single dispatch

- **Patch** `ggml-webgpu-single-dispatch-storage.patch`.
- **Scope** Use local storage for the bind group and parameter offset of one
  dispatch. Keep up to 16 bindings on the stack, including the uniform slice.
  Larger binding lists and multi-dispatch batches use dynamic storage.
- **Contract** The cache reads each binding list synchronously and owns its
  retained keys. Uniform placement, command order, direct and indirect launch,
  and profile label ownership follow the same path as a batch.
- **Validation and removal** The ordinary and GPU-profile recorder cases cover
  cold and warm encoding through both single-dispatch entry points, including
  15 storage entries, uniform packing, and separate and batched compute passes.
  Retire the patch when upstream provides equivalent bounded staging storage.

## Local descriptors for convolution, GDN and elementwise dispatches

- **Patch** `ggml-webgpu-local-op-params.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Use local arrays for the uniforms and storage descriptors of SSM
  convolution, gated delta net, unary and binary operations. Pass the populated
  portion to the existing single-dispatch builder in both WebGPU recipes.
- **Contract** The builder copies uniforms and consumes entries synchronously.
  Queued commands retain their buffer handles, and profile results own labels.
  Gated delta net uses at most twelve storage entries before the uniform.
- **Validation and removal** Record cold and warm dispatches in both providers,
  including combined bindings and deferred queue consumption. Compare uniforms,
  bindings and allocations. The recorder measures native host allocations.
  Remove the patch when upstream avoids the equivalent temporary allocations.

## Local descriptors for copy, scale, RMS norm with multiply, and softmax

- **Patch** `ggml-webgpu-stack-hot-encode.patch` against llama.cpp `b12973`.
- **Scope** Stage uniforms and storage descriptors locally and borrow pipelines
  from the existing insertion-only caches during synchronous encoding. The
  single-dispatch builder retains the queued resources and profile labels.
- **Validation and removal** Recorder tests exercise warm allocations, uniform
  bytes and optional bindings in both modes, including aliases and deferred
  submission. Remove when upstream offers equivalent staging and cache reuse.

## Cached pipelines for convolution, GDN and elementwise dispatches

- **Patch** `ggml-webgpu-borrow-op-pipelines.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Borrow cached SSM convolution (including SiLU and gate fusions),
  gated delta net, unary and binary pipelines during synchronous encoding in
  normal and profile WebGPU builds.
- **Contract** The shader library owns the cached pipelines. Encoding keeps
  the GPU handles needed by commands and copies labels into profile results.
- **Validation and removal** The native command recorder checks warm allocation
  budgets and verifies deferred execution and profiling labels after cache and
  library release. Remove when upstream avoids the equivalent owning copies.

## Matrix dispatch staging and pipeline ownership

- **Patches** `ggml-webgpu-matmul-local-params.patch` followed by
  `ggml-webgpu-borrow-matrix-pipelines.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Keep matrix, matvec and Hadamard uniforms and storage bindings in
  local arrays. Borrow the cached matrix pipeline during synchronous encoding.
  Keep ownership for optional or explicit diagnostic matvec pipelines and the
  MMVQ quantization pass.
- **Contract** Preserve the base 16 uniform words and the 17- and 20-word
  epilogues. Stage the MMVQ pair in order before releasing either descriptor.
  A warm matvec checks device health before borrowing, and arena uploads,
  queued resource handles and profiling labels retain their existing owners.
- **Validation and removal** Check warm allocation bounds, cache growth,
  terminal devices and delayed command execution in both providers. Remove
  these patches when upstream stages bounded values and borrows equivalent
  pipelines safely.

## WebGPU graph encoding summaries

- **Patch** `ggml-webgpu-drop-unused-graph-results.patch` against llama.cpp
  `7dca4a8daa`.
- **Scope** Consume the kernel count and profile labels as each operation is
  encoded. Skip storing a second copy of the summaries for the entire batch.
- **Contract** Encoded summaries own counts and optional label strings. The
  encoder retains GPU resources independently, and the timestamp collector still
  owns its labels. Submission and parameter arena boundaries stay the same.
- **Validation and removal** Run graph and submission tests in both provider
  modes and the profile query boundary tests. Remove this patch when upstream
  consumes the summaries without storing the extra copies.

## Profile query capacity with multi-dispatch operations

- **Patch:** `ggml-webgpu-profile-query-budget.patch`.
- **Scope:** This profile-only correctness repair follows a source-bound counterexample showing that a valid multi-dispatch operation could exceed the existing profile QuerySet before the next collection. It is separate from normal submission tuning.
- **No-patch alternative:** leave profiling disabled or restrict profiled graphs to avoid the problematic boundary. Neither makes arbitrary accepted profiled batches safe.
- **Contract:** every timestamped dispatch consumes one arena slot. Reserve queries using that actual slot capacity, including nominal-batch overshoot, and assert during profile initialization that the capacity is at most half the query limit. Keep collection after complete graph batches; do not flush inside the builder or introduce new encoder/name ownership.
- **Integration:** run a checked profile-only stage immediately before the optional Q8 diagnostic. Review upstream contracts and record the selected input, patch and final output. Normal prepared source and the shared ABI/schema/shaders remain byte-identical.
- **Validation and limits:** the native diagnostic provider executes the actual graph loop and query collector with recorded WebGPU calls. A typed encoding callback supplies controlled multi-dispatch counts; capacity and collection assertions do not depend on a copied graph-loop implementation. These cases do not execute GPU kernels or validate the complete device initializer. Actual profile runtime validation remains a separate check.
- **Removal condition:** remove the stage and its preparation/build/provenance/test wiring when upstream reserves queries for every accepted batch or supplies an equivalent safe collection boundary.


## F32 small-M prefill register tiles

- **Patch:** `ggml-webgpu-f32-small-m.patch`.
- **Scope:** Only F32/F32/F32 matrices with K>=128, M1..4 and N>=5, without subgroup matrices or source overlap, use narrower existing register tiles. Existing N<=4 matvec routing, other types and fallback geometries remain unchanged.
- **Contract:** use the pinned upstream register-tile WGSL and TK8 accumulation unchanged. M1 uses tileM1; M2..4 use tileM4. Both use tileN1 and a 1x32 workgroup. Effective geometry is part of pipeline equality/hash before lookup, and profile names distinguish it. Parameter bytes, binding layout and dispatch grid remain unchanged.
- **Integration:** a checked header-only stage follows host assembly and precedes optional profile stages. Normal/profile shader-library identities change; host source, shared bindings/schema and canonical WGSL inputs do not. No extra runtime profile or native API is added.
- **Validation and limits:** source-bound admission/cache/factory/dispatch checks cover boundaries and guarded fallbacks. Private software-GPU geometry comparisons informed the scope; target-device/model speed and model quality are not established by those results. Revalidate arithmetic, layouts and performance before widening the scope.
- **Removal:** remove this stage and its metadata/tests when upstream provides a suitable equivalent or the specialization is no longer useful. Re-review upstream factory, key, geometry decisions, reg-tile loads/accumulation and dispatch contracts on pin changes.


## MoE gather logical lane groups

- **Patch:** `ggml-webgpu-moe-gather-logical32.patch`.
- **Scope:** Distribute only the existing skipped-slot zero loop among logical groups of at most 32 lanes; the grouping is independent of hardware subgroup features. Preserve expert counting, prefix/tile construction and slot-position atomics.
- **Contract:** shared storage and its expert capacity, existing barriers/atomics, seven parameter words, five bindings, gather grid, cache key and factory label remain unchanged. Partial final groups skip only zeroing; supported input/index/binding contracts are not widened. Matrix and matvec arithmetic are unchanged.
- **Integration:** a checked stage after F32 small-M embeds only the derived gather in a dedicated header and changes its factory source selection. Canonical upstream files and the existing matrix group-skip stage remain intact. Normal/profile library and gather identities are recorded separately from the base ABI/schema.
- **Validation and limits:** source-bound stage, ownership, factory/cache and unchanged-dispatch checks cover skipped/live slots and workgroup boundaries. Private software-GPU checks informed the candidate; benefits are not universal, and target-device/model performance is not established.
- **Removal:** remove the stage and its build/provenance plumbing when upstream supplies an equivalent or it ceases to be useful. Re-review gather ownership, metadata capacity, factory specialization and downstream dispatch ordering on upstream changes.

## Floating-point matmul vec4 layout guards

- **Patches:** `ggml-webgpu-matmul-vec4-layout.patch` and `ggml-webgpu-matmul-vec4-layout-profile.patch`.
- **Scope:** Existing F32/F16 ordinary and indexed matrix/vector factories selected vec4 on shape alone, allowing accepted padded or offset views to read rounded-down addresses. This repair uses the existing scalar fallback.
- **Contract:** test actual binding-relative input offsets, including merged source bindings, and active higher-dimensional strides before the factory cache lookup. Matrix stores also require the destination offset to align to four elements. Keep existing shape/type guards, scalar/vector cache dimensions, aligned shader bytes, uniforms, bindings, grids, quantized paths and gather behavior. Extent-one strides are unused.
- **Integration:** append a checked stage after the existing normal/profile prefixes. The profile patch accounts for the optional diagnostic's separate key builder. Record actual final compiled identities. No vendor files or shader source are modified.
- **No-patch alternative:** callers can materialize aligned contiguous inputs, or avoid the affected layouts. This does not repair accepted operations using existing views.
- **Validation and limits:** source-bound caller/factory checks compare both profile modes, alignment residues, active/unused strides, merged offsets, cache order and unchanged shader/parameter contracts. Full pinned-header syntax and actual runtime checks are distinct gates. Falling back changes the existing reduction partition; incorrectly addressed outputs are not a numerical oracle. This correctness repair makes no speed or model-quality claim.
- **Removal:** retire the stage and associated preparation/build/provenance/tests when upstream checks the same layout conditions or supplies unaligned-safe loads/stores. Re-review binding rebasing and factory/key ownership on upstream updates.

## Tight routing-independent MoE tile capacity

- **Patch:** `ggml-webgpu-moe-tight-tile-bound.patch`.
- **Scope:** Keep the current slot width L=32 and replace only its shared capacity helper after the checked normal/profile final stages. No shader, graph, parameter, key, indirect dispatch or runtime readback is added.
- **Bound:** with nominal slots S, experts E and A=min(E,S), use A+floor((S-A)/L). For a nonempty experts and V valid slots, sum ceil(c_e/L)=a+sum floor((c_e-1)/L)<=a+floor((V-a)/L)<=A+floor((S-A)/L). Assign one slot to A experts and concentrate the remainder to attain this generic bound. Duplicate IDs and skipped slots remain supported; real routing occupancy is not assumed.
- **Allocation and dispatch:** descriptor capacity, aligned binding size and direct matrix workgroups use the same helper. The result is at most S and does not add uint32 arithmetic overflow. Existing tensor-product, size_t, device capacity and grid admission limits remain unchanged. Single-token matvec dispatch is unchanged.
- **Integration:** apply the individual patch in the final normal/profile composition and record actual final compiled copies. Canonical templates and the upstream checkout remain untouched.
- **No-patch alternative:** retain the conservative existing allocation/dispatch upper bound or wait for an upstream equivalent.
- **Validation and limits:** source-bound integer/extremal routing, real ggml allocator, recorded binding/grid and normal/profile syntax checks cover the shared contract. Reduced empty workgroups or descriptor bytes are not measured speed or peak-memory claims; target-device/model performance remains unestablished.
- **Removal:** remove the stage, patch, preparation/build/provenance and related tests when upstream provides an equivalent bound or the owner drops it. Recheck gather descriptor emission and tensor/device arithmetic contracts on upstream updates.

## Exact field loads for independent indexed IQ2_S decode

- **Patch** `ggml-webgpu-indexed-iq2-s-field-loads.patch` for llama.cpp `7dca4a8daa`.
- **Scope** Decode the lane’s two low-code and sign bytes and its high-code and scale bytes in the existing independent indexed IQ2_S accumulator. Reuse the decoded scale across the lane’s two grid entries. Retain the operation order, weights, binding windows, subgroup routing and dispatch geometry.
- **Integration** Apply to the existing derived indexed accumulator after its IQ3_S patches in normal and profiling builds. The canonical ordinary and cooperative shaders use their existing accumulator. Review the 82-byte layout, alignment and binding-window loader when updating upstream.
- **Validation and limits** Check each field against independent GGML references. Verify emitted shaders and binding metadata for independent, cooperative, and split-weight cases. Software timing covers reduced resident expert counts and requires a dynamic subgroup control before comparison.
- **Removal** Keep the existing accumulator if the gain does not reproduce or retire this patch when upstream emits equivalent field loads.

## Selected code loads for independent indexed IQ3_XXS decode

- **Patch** `ggml-webgpu-indexed-iq3-xxs-selected-code.patch` for llama.cpp `7dca4a8daa`.
- **Scope** Read the four IQ3_XXS code bytes used by each lane of the independent indexed matvec. The lane still reads the full packed signs and scale word and accumulates its results in the original order.
- **Integration** Apply to the derived indexed accumulator in normal and profiling modes. Review the 98-byte block layout, subgroup lane mapping, and indexed word loader on upstream updates.
- **Validation and limits** Verify emitted shaders and binding metadata for single
  and split weights. Compare output bits and guards in software WebGPU with a
  compact synthetic bank and with selected experts at their original offsets
  in a three-binding E512 bank. Real-weight and physical-device throughput
  remain unmeasured.
- **Removal** Retire when upstream emits the selected code load in the independent indexed accumulator.

## Independent IQ3 four-row loop splitting

- **Patch:** `ggml-webgpu-iq3s-row-split.patch`.
- **Scope:** Split only the existing independent indexed IQ3_S accumulator's row0..3 loop into row0..1 and row2..3, keeping its four accumulators. Do not change the canonical accumulator, ordinary/cooperative shaders, selector or supported subgroup widths.
- **Contract:** the existing factory supplies OUTPUTS_PER_WG=4. Preserve one source-level activation-block load, every row's decoder/FP expression and K order, return layout, main/partial-subgroup completion, reductions, parameters, bindings, geometry, cache and queue behavior. Pin and recheck this factory contract rather than applying the literal two-row split to another row count.
- **Integration:** apply the split to the derived accumulator after the field-load patch. Anchor it to the IQ3_S format guard and its 110-byte block decoder. Re-embed the derived accumulator with the same main and common declarations in normal and profiling builds.
- **No-patch alternative:** keep the existing single four-row loop or wait for an upstream equivalent. This avoids maintaining another source specialization.
- **Validation and limits:** source-bound inverse/row-order/tail checks and actual factory/cache tests cover fixed widths16/32/64. Private software hot-only comparisons informed the choice; native load/register behavior, streaming/model performance and target-device gains are not established. Reusing the same mathematical source order is not a universal cross-compiler FP-bit guarantee.
- **Removal:** remove this patch and its preparation/build/provenance/tests when upstream provides equivalent code generation or the owner drops the specialization. Re-review the derived field-load input, four-row factory, preprocessor and emitter after upstream changes.


## Independent subgroups for indexed IQ2 and IQ3_XXS decode

- **Patch** `ggml-webgpu-indexed-low-bit-subgroups.patch` against llama.cpp
  `07ba74babd`, after the checked fixed-width indexed selector and the
  IQ3_S accumulator patches.
- **Scope** Use the existing four-row independent subgroup kernel with
  IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS weights, broadcast F32 activation,
  I32 IDs, F32 output, and either K2304/M2304/top-8 or K2560/M640/top-10.
  Require one token and logical subgroup widths of 16 or 32. The existing
  shape, buffer-range, and device-limit checks remain authoritative.
- **Contract** Keep the GGUF layouts, per-format lookup tables, five bindings,
  and parameters. Use the existing accumulators with 16 logical lanes or
  more per 256 weights. Each subgroup owns four output rows and completes
  its reduction without a workgroup barrier. Reduction order can differ
  from cooperative execution. No weight copies or scratch buffers are needed.
- **Validation and removal** Record actual dispatches and compare the emitted
  shaders with GGML's CPU dequantizers on both shapes, including repeated IDs
  and skipped slots. Remove the extension when upstream supports equivalent
  indexed subgroup execution. Recheck each format's template and the
  subgroup mapping after upstream updates.

## Independent subgroups for indexed IQ1 decode

- **Patch** `ggml-webgpu-indexed-iq1-subgroups.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Use the existing independent indexed matvec for IQ1_S and IQ1_M
  at K2304/M2304, eight selected experts, one token, and a shared F32
  activation. Require a fixed subgroup width of 16 or 32 and use the
  existing checks for physical binding ranges and dispatch limits.
- **Contract** Each subgroup owns four output rows. Use the existing packed
  decoders, parameters, and buffer bindings without a weight copy or scratch
  buffer. F32 reduction order can differ from cooperative execution.
- **Validation and removal** Compare actual dispatch and binding ranges,
  then compare both emitted kernels with GGML's CPU dequantizers including
  repeated and skipped expert IDs. Remove the patch when upstream provides
  equivalent indexed subgroup selection.

## Portable subgroup widths for indexed decode

- **Patch** `ggml-webgpu-indexed-portable-subgroups.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Use the advertised maximum as the logical width when it is 16
  or 32 and the advertised minimum is at least 8. Apply the existing
  tensor-shape, precision, physical binding, and dispatch limits for the
  independent indexed matvec. Fixed widths keep their existing choices.
- **Contract** A 128-lane workgroup owns four rows per logical subgroup. The
  existing shader distributes virtual lane IDs across active physical
  lanes when a subgroup is smaller. Additional physical subgroups leave the
  output untouched. Pipeline keys and dispatch geometry use the logical
  width. The device uses its ordinary subgroup feature and can choose the
  actual width. Bindings, formats, and GPU allocations are unchanged.
- **Validation and removal** Check dispatch, binding caps, and unsupported
  subgroup ranges in both providers. Replay the emitted shaders at physical
  widths 8, 16, and 32 and compare each output with GGML dequantization and
  an independent dot product. Remove the overlay when upstream can choose
  the independent path over the same ranges. Recheck the virtual-lane
  mapping and active-lane reduction after upstream updates.

## Independent indexed MXFP4 and Q4_0 decode

- **Patches** `ggml-webgpu-indexed-mxfp4-q4-subgroups.patch` and
  `ggml-webgpu-indexed-mxfp4-scale.patch` against llama.cpp `07ba74babd`.
- **Scope** Admit K2880/M2880 MXFP4 with four selected experts and
  broadcast or per-slot activation. Admit eight selected experts on
  K2816/M1408 Q4_0 with broadcast activation and K704/M2816 Q4_0 with
  per-slot activation. Require one token, F32 activations and output, a
  checked binding, and logical width 16 or 32. Use the existing fixed and
  portable width rules.
- **Contract** Preserve each weight layout, addressing, activation stride,
  and output ownership. Reduce four rows per logical subgroup and allow
  the corresponding change in F32 reduction order. Read the MXFP4 exponent
  from its containing word and construct the E8M0 half-scale directly
  from its bits, including the two subnormal codes. Apply this change to
  the independent indexed accumulator.
- **Validation and removal** Compare the emitted shaders with GGML CPU
  dequantization and an independent dot product for broadcast and per-slot
  activations, skipped IDs, and physical widths 8, 16, and 32. Verify
  dispatch and binding limits on both providers. Remove these patches when
  upstream covers the same shapes and scale loads. Review the 17-byte
  MXFP4 block and subgroup mapping on upstream updates.

## Independent indexed Q4_K decode

- **Patch** `ggml-webgpu-indexed-q4-k-matvec.patch` against llama.cpp
  `7dca4a8daa`. Apply after the existing independent indexed decode overlays.
- **Scope** Admit single-token Q4_K with 256 experts and eight selections.
  K2048/M512 uses one shared F32 input, and K512/M2048 uses per-slot input.
  Require fixed width 32 or an advertised 8–32 range, and a validated single
  weight binding. The existing cooperative path remains the fallback.
- **Contract** Use four rows per independent subgroup and the existing virtual
  lane mapping when the active width is smaller than 32. Keep the canonical
  Q4_K decoder, binding layout, uniform ABI and buffer allocation. F32
  reduction order may differ from the cooperative kernel.
- **Validation and removal** Check encoder geometry, full bank bounds and
  fallback in both modes. Replay the emitted WGSL with independent packed
  dequantization, per-slot input, repeated or skipped IDs and padded grids.
  Remove this selector overlay when upstream admits these shapes with
  equivalent accuracy and dispatch performance.

## Aligned windows for oversized indexed weights

- **Patches** `ggml-webgpu-indexed-weight-windows.patch` and
  `ggml-webgpu-indexed-third-weight-window.patch` against llama.cpp
  `07ba74babd`; `ggml-webgpu-indexed-iq4-nvfp4-weight-windows.patch`
  adds IQ4_NL and NVFP4.
- **Scope** Place the supported K2880/M2880 MXFP4, K2816/M1408 Q4_0, and
  K704/M2816 Q4_0 expert tensors in one WebGPU buffer and bind up to three
  ranges when one storage binding is too small. Use packed, contiguous
  weights with an aligned buffer offset. The entire allocation must fit the
  device buffer limit. Cuts align to both expert strides and the device
  storage offset alignment.
  The IQ4_NL and NVFP4 extension covers K2304/M2304 and K1152/M2304,
  including their existing grouped row tiles and indirect grid. NVFP4
  supports the existing F32 accumulator selected by BF16 or F32 precision.
- **Contract** Check each range, its source device, the matrix and vector
  resource limits, and the gather scratch before using the GPU path.
  Decode and prefill use the same planner and source allocation. Loader
  metadata can select WebGPU on compatible devices. A packed tensor
  explicitly placed on a host buffer stays on that backend. Q2_0 keeps its
  checked two-range limit. The eligible shape for automatic file-load
  placement is described in Checked allocation for automatically placed
  expert weights below.
- **Integration** Include the window count in the shader cache key and pass
  the word boundaries in the existing uniform. Read the original packed
  words without a copy or a new weight allocation. Each paired Q4_0 load
  fits completely within one expert and picks its range once.
- **Validation and removal** Exercise loader and scheduler admission,
  physical bounds, and the two- and three-window binding layouts for
  matrix and vector execution. Remove when the underlying backend supports
  equivalent indexed operands larger than the storage binding limit.

## Checked allocation for automatically placed expert weights

- **Patches** `llama-model-expert-storage-retry.patch` for the shared loader
  and registry declarations, and `ggml-webgpu-expert-storage-retry.patch`
  for the WebGPU provider, against llama.cpp `07ba74babd`.
  Apply after indexed weight windows and the optional file-backed rows overlay.
- **Scope** Only file and shard loads may automatically choose extra WebGPU
  expert storage. Alongside oversized expert banks, admit indexed Q2_0 banks
  with K1152/M2304, 128 stored experts and eight selected experts after the
  same binding, buffer, grid and scratch checks. Resolve the real model buffer
  allocations before mapping or reading weights. Retry once with ordinary
  placement on a live device when the allocation reports only out-of-memory.
- **Contract** Successful allocations are reused directly. Scope status
  takes precedence over Dawn's buffer handle. Release provisional buffers
  before reopening files. Keep resident split encoding, explicit placement,
  Q2 policy, and cancellation behavior.
- **Validation and removal** Exercise bounded cumulative allocation with a
  non-null failing handle, rollback, other error scopes, and device loss.
  Remove when upstream can recover from cumulative placement exhaustion
  before uploading weights.

### Context memory after automatic placement

- **Patches** `llama-context-expert-storage-retry.patch` for the shared
  context and public declarations, and `ggml-webgpu-context-storage-retry.patch`
  for the WebGPU provider, against `07ba74babd` after the model-load retry.
- **Scope** While initializing a context for a file model with optional
  expert placement, check allocations on the promoted device. Resolve
  WebGPU errors before admitting each new backend context or tensor buffer.
  Context creation for other models and ordinary graph execution keep
  their existing allocation path.
- **Contract** `llama_init_from_model_with_allocation_status` reports when
  the caller can release a model and load the same files once with
  `llama_model_load_without_optional_expert_storage`. Pure allocation
  exhaustion permits retry only after the healthy device completes queued
  work. Validation, internal errors, failed waits and device loss return a
  terminal allocation result. Explicit placement overrides, load options, context parameters,
  split order, and existing entry-point signatures remain available.
  The caller owns the model and must free it before retrying.
  CPU profiles expose the same ABI and use ordinary loading and context
  initialization because they have no registered WebGPU allocation hooks.
- **Validation and removal** Exercise native allocation and cleanup
  with non-null error buffers. Check model loading and context
  construction under the same simulated device budget, including
  explicit shards. Remove when the upstream loader and backend expose
  equivalent allocation results and support optional placement recovery.

## Wider indexed prefill for low-bit expert projections

- **Patch** `ggml-webgpu-indexed-low-bit-wide-prefill.patch` against llama.cpp
  `07ba74babd`, after the indexed weight windows and live-grid patches.
- **Scope** Apply the existing wider output row tiles and live grid to the
  K2304/M2304 broadcast IQ1, IQ2 and IQ3 layouts with 128 experts and eight
  routes. Extend the existing NVFP4 F32-accumulating path to 2–127 tokens.
- **Contract** Keep the existing packed representation, inner K traversal,
  activation staging, accumulator precision, and gather descriptor format.
  The row tile follows the device's workgroup storage limit. The existing
  device-written argument permits indirect dispatch when its maximum grid fits.
- **Validation and removal** Exercise the usual direct and indirect setup,
  workgroup storage limits, and NVFP4 F16 fallback in the native provider.
  Remove when upstream provides comparable row tiling and dispatch for these
  indexed layouts.

## Wider Q2_0 indexed prefill for a full batch

- **Patch** `ggml-webgpu-indexed-q2-wide-prefill.patch` against llama.cpp
  `7dca4a8daa`, after the shared low-bit prefill and scaled-matmul overlays.
- **Scope** Reuse 64- or 128-row tiles and live dispatch for a contiguous
  K1152/M2304 Q2_0 tensor with one weight binding, 128 experts, eight
  input routes and 128 tokens. The existing checks bound the grid and the
  shared memory, and use the direct grid when the shared argument is unavailable.
- **Contract** Keep the packed weight representation, K order, input and output
  bindings and the gather descriptors. Use the original tile for split weights,
  partial batches and other shapes. The live grid uses the existing 12-byte
  argument buffer.
- **Validation and removal** Exercise live-grid activation, full and partial
  batches, split-weight fallback and shared-memory limits in both native
  providers. Replay the emitted gather and matrix shaders in software WebGPU,
  including a transition to a zero-workgroup indirect dispatch. Remove when
  upstream supports equivalent tiling and dispatch.

## Wider indexed IQ2_S and IQ3 expert gate and up prefill

- **Patch** `ggml-webgpu-512-expert-gate-prefill.patch` against llama.cpp
  `7dca4a8daa`, after the indexed tiling and row-vector overlays.
- **Scope** Use the existing K32/M128 kernel with row vectors for contiguous
  single-binding K2560/M640 projections with 512 experts and ten routes.
  IQ2_S uses this tile from 39 to 128 tokens. IQ3_S and IQ3_XXS use it from
  5 to 128 tokens, including the one- and two-column paths.
- **Contract** Keep the half-precision accumulation order, packed weights,
  gather descriptors, and storage buffer allocations. The kernel needs 64
  invocations and 10,496 bytes of workgroup memory for IQ2_S or 10,512 bytes
  for IQ3. Other layouts and F32 accumulators use the prior selections.
- **Validation and removal** Check the generated shader and direct grids and
  exercise capacity and token-count boundaries. Compare output and timing
  using software WebGPU. Remove when upstream supplies equivalent tiling and
  sparse-column processing for these shapes.

## Wider IQ4_NL expert down prefill

- **Patch** `ggml-webgpu-iq4-expert-down-prefill.patch` against llama.cpp
  `7dca4a8daa`, after the indexed tiling and paired-half overlays.
- **Scope** Use the existing K32/M128 paired-half kernel for a single aligned
  K640/M2560 weight binding with 512 experts and ten input slots per token.
  Require aligned F32 input, F32 output, 39 to 128 tokens, 64 invocations and
  at least 10,496 bytes of workgroup memory.
- **Contract** Keep the packed weights, bindings, gather descriptors and
  accumulation order. The paired decoder handles unusual scales through the
  existing F32 conversion. Other input layouts use the previous selection.
- **Validation and removal** Check shader selection, grid, and the alignment,
  storage and token boundaries with the native provider. Replay the actual
  shaders with different routing distributions and scale classes. Remove when
  upstream supplies an equivalent path for this projection.

## NVFP4 expert down prefill with up to four active columns

- **Patch** `ggml-webgpu-nvfp4-stream-columns.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Use direct row accumulation when an NVFP4 K1152/M2304 down-projection
  tile has one to four live columns. Require 128 experts, eight slots, 5 to
  128 input tokens, aligned activations, F32 accumulation, and a 128-row tile.
- **Contract** Reuse the existing staging space to round each input column to
  F16 once. Decode packed weights as each row is consumed and accumulate in
  ascending K order. Keep gather, weight windows and dispatch geometry. Other
  column counts use the regular tiled kernel. The workgroup-uniform count
  adds 16 bytes to the existing shared-memory requirement.
- **Validation and removal** Verify the cache, direct and indirect ownership,
  shared-memory limit and token boundaries. Replay single and split bindings
  against regular staging and independent F32 dot products. Remove when
  upstream processes narrow expert tiles with equivalent precision and buffers.

## IQ4_NL prefill with seven or eight active columns

- **Patch** `ggml-webgpu-iq4-prefill-row-pairs.patch` against llama.cpp
  `7dca4a8daa`, after the paired-half and packed shared-load overlays.
- **Scope** Select the K32 or K64, 128-row paired-half IQ4_NL path for aligned,
  contiguous K1152/M2304 per-slot or K2304/M2304 broadcast projections.
  Require 12 to 128 input tokens for K32 and 128 input tokens for K64, with
  128 stored experts, eight selected experts, aligned F32 input and F32
  output, and 64 invocations. Require 10,512 bytes
  of workgroup storage for K32 and 20,752 bytes for K64.
  Stream only tiles with seven or eight routed columns.
- **Contract** Round each activation to half once per K chunk. Reuse the
  weight staging space for two activation panels and read each activation
  vector once per two output rows. Decode the original packed weights and
  retain half accumulation in ascending K order. Other tile populations
  within these pipelines use shared vec4 staging. Aligned K64/M128 IQ4_NL
  tiles also use vec4 staging at the regular 20,736-byte limit. The uniform
  count adds 16 bytes of shared storage. Buffer allocations, routing, grids
  and weight windows keep their existing layout. Compile-time shader assertions
  bind the two panels and output rows per invocation to the tile geometry.
- **Validation and removal** Verify normal and profiling encoder selection,
  the token and shared-memory limits, and cache separation. Compare the
  emitted shader with the existing path on full expert banks, including mixed
  tile populations. Remove when upstream supplies the same numerical and
  layout behavior and can process these tiles with comparable throughput.

## Empty IQ4_NL prefill tiles

- **Patch** `ggml-webgpu-iq4-prefill-empty-tiles.patch` against llama.cpp
  `7dca4a8daa`, after the IQ4_NL row-pair overlay.
- **Scope** Exit before the K loop when an IQ4_NL row-pair or aligned vec4
  staging workgroup has no gathered slots. Direct dispatch can include these
  workgroups when it uses the upper grid bound.
- **Contract** The row-pair path already reads its column count uniformly.
  The regular vec4 path replaces the existing staging barrier with a uniform
  load of the first activation offset. Empty workgroups put a marker there.
  Live offsets are divisible by four, and use the same storage and bindings.
- **Validation and removal** Compare emitted normal and profiling shaders on
  empty, partially populated, and compact grids. Remove when upstream omits
  empty IQ4_NL workgroups with equivalent staging and buffer use.

## IQ4_NL prefill with nine to sixteen active columns

- **Patch** `ggml-webgpu-iq4-prefill-column-pairs.patch` against llama.cpp
  `78ab1ed222410777bc1431254de47f2fae04428f`, after row pairs and empty tiles.
- **Scope.** On Apple, reuse each staged weight vector for two activation
  columns in the existing K32/M128 IQ4_NL tile. Require 128 input tokens,
  eight active experts out of 128, a single weight binding, and either a
  K1152/M2304 per-slot or K2304/M2304 broadcast projection.
- **Contract.** The existing workgroup barrier, half-precision accumulator
  and K order apply separately to each column. Reuse the existing zero
  padding for an odd final column and write only live output slots. Other
  tile populations continue through their existing branches. Resource sizes,
  the gather and parameter layouts, and dispatch geometry are unchanged.
- **Validation and removal.** A physical Apple comparison with full 128-expert
  banks at both shapes checked every output and guard with deterministic
  activations and routing. The current provider retains those small-column
  computations alongside its empty-tile exit. Recheck the emitted normal
  and profiling shaders, cache selection, and the split and short-batch
  fallbacks at a pin update. Remove when upstream handles these column
  populations with equivalent arithmetic and staging.

## Fixed F32 projection for K2304 and M128

- **Patch** `ggml-webgpu-f32-fixed-projection.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Use fixed vec4 dot rounds for the aligned single-column F32
  projection. Each workgroup still produces four rows with 256 invocations.
- **Contract** Keep the lane-to-K mapping, accumulation order, subgroup
  reduction, bindings, and uniform fields. Two rounds cover every lane and
  only 64 lanes participate in the third. The single column does not reuse
  the reduction scratch after the result is written.
- **Validation and removal** Check cache identity, fallback for other shapes
  and layouts, and the dispatch grid. Remove when upstream specializes the
  same full tiles or provides equivalent performance.

## F32 logit softcap

- **Patch** `ggml-webgpu-scale-tanh-softcap.patch` against llama.cpp
  `07ba74babd`, after the scale/unary and graph lifetime overlays.
- **Scope** Apply the existing scale/unary fusion to consecutive F32
  scale, TANH, and optional final scale operations. Muse Glimmer's
  independent output multiplier stays before the softcap.
- **Contract** Keep the original TANH clamp, affine coefficients, and
  order of application. Different activation kinds use separate pipelines.
  The existing guards retain intermediate outputs with other readers.
- **Validation and removal** Exercise the vocabulary-wide graph and its
  intermediate consumers. Remove once upstream fuses the same sequence.

## Sigmoid attention gate for the K6656 projection

- **Patch** `ggml-webgpu-muse-sigmoid-gate.patch` against llama.cpp
  `07ba74babd`, after the existing Q8 sigmoid gate overlay.
- **Scope** Fuse the Q4_K or Q8_0 K6656/M4096 single-token projection,
  sigmoid, and multiplication by the attention result. Use the ordinary
  fixed subgroup 16 or 32 projection and its existing accumulator.
- **Contract** Keep the packed weights and matching graph order. The
  existing ownership and byte-range checks admit disjoint output and exact
  reuse of the attention result. Graph breaks and other consumers retain
  separate dispatches.
- **Validation and removal** Exercise both quantizations, the existing
  Q8_0 shape, and the in-place and rejection paths. Remove when upstream
  provides equivalent checked gate fusion.

## L2 normalization with an affine scale

- **Patch** `ggml-webgpu-l2-norm-scale.patch` against llama.cpp
  `07ba74babd`, after the row-norm and scale/unary fusion overlays.
- **Scope** Fuse adjacent L2 normalization and scale operations on F32
  rows. Keep the normalized result and affine coefficients in their
  original arithmetic order within one dispatch.
- **Contract** Reuse the RMS-scale layout, range, and intermediate lifetime
  checks. Select L2 and RMS shader pipelines separately. Preserve the
  longer scale/unary fusion and the existing vectorized RMS path.
- **Validation and removal** Check dispatch and pipeline reuse in both
  profiles, including intermediate readers and aliased buffers. Remove
  once upstream provides equivalent L2-scale fusion.

## Dynamic short-convolution suffix

- **Patch** `ggml-webgpu-short-conv-dynamic.patch` against llama.cpp
  `07ba74babd`, after the short-convolution and dispatch storage overlays.
- **Scope** Fuse the four dynamic tap contributions, residual addition and
  affine scale in a single-token F32 graph. Keep the preceding static
  convolution, first history window and state update.
- **Contract** Match the exact tap/window layout and accumulation order. Keep
  intermediate graph outputs alive for other readers. Bind the original
  tensors without scratch buffers. Allow exact output reuse of the convolution
  or residual row and reject overlapping ranges in all other cases.
- **Validation and removal** Exercise ordinary and profiled dispatch, row tails,
  the graph allocator's in-place layout and readers across graph slices. Remove
  when upstream provides equivalent fusion for the dynamic suffix.

## Packed bytes for wide Q6_K decoding

- **Patch** `ggml-webgpu-q6-packed-decode.patch` against llama.cpp
  `c212d25ad`.
- **Scope** Use the existing independent Q6_K matvec path with aligned F32
  activations, K1536 through K5120, and at least 8,192 output rows.
- **Contract** Share the block's half-word offset across the quantized loads
  and reconstruct four six-bit codes at a time. Read each four-element F32
  activation group as a vector. Keep the original scalar parameter units,
  bindings, arithmetic order, subgroup geometry, and tensor storage.
- **Validation and removal** Check selection and cache reuse at the alignment
  and shape boundaries. Compare real model weight slices against the original
  shader and an independent Q6_K reference. Remove once upstream provides
  equivalent field and activation loads.

## Packed activations for common Q6_K decode projections

- **Patch** `ggml-webgpu-q6-k-packet-matvec.patch` against llama.cpp
  `ee4671584c`. Apply after the existing Q6_K packed decode and ordinary Q4_K
  packet overlays in both WebGPU recipes.
- **Scope** Select aligned F32, unbatched single-column Q6_K matvecs on the
  existing fixed SG16/32 independent path. Use eight rows per subgroup for
  K6144/M5120, K2560/M6144 on SG32, and the K19968/M6656 projection on SG32.
  Use four packed rows for K6144/M2560 on SG32 and K2560/M6144 on SG16. Keep
  the earlier wider packed rule, requested subgroup and MMVQ admission.
- **Contract** Keep the original bindings, packed weights and scalar uniform
  units. The four-group vector dot retains each group's F32 accumulation
  order. The dispatch accounts for eight rows when that shader is selected.
  There are no new scratch buffers or weight copies.
- **Validation and removal** Check real host selection, grid, alignment and
  cache reuse. Replay emitted WGSL against the previous shader and independent
  Q6_K reference. Remove when upstream implements equivalent activation reuse.

## Wider indexed output tiles

- **Patch** `ggml-webgpu-indexed-wide-row-tiles.patch` against llama.cpp
  `c212d25ad`.
- **Scope** Expand the existing 64-row IQ4_NL and F32-accumulated NVFP4
  prefill paths when the weights are aligned and contiguous. Choose 128
  rows at 10,496 B for K32. For K64 choose 80, 96, or 128 rows at
  14,592, 16,640, or 20,736 B of workgroup storage, respectively.
  `ggml-webgpu-indexed-iq4-partial-prefill.patch` extends the same IQ4_NL
  selection to aligned single-binding batches of 2 through 127 tokens.
- **Contract** Keep 64 lanes, the 32-slot gather descriptors, the K tile and
  accumulation order, and the buffer layout. The direct and indirect grids
  use the chosen row tile, including a partial tile for 2,304 rows at 80
  rows per group. No persistent buffers are added.
- **Validation and removal** Compare whole outputs and independent references
  with real quantized weights and several routing distributions. Verify the
  storage thresholds, cache entries, and indirect arguments on the complete
  provider. Remove once upstream reuses activation tiles across equivalent
  row groups for this path.

## Compact BF16 single-column matvec

- **Patch** `ggml-webgpu-compact-bf16-matvec.patch` against llama.cpp
  `c212d25ad`.
- **Scope** Use contiguous BF16 weights, F32 input and output, one input
  column, one batch, and separate source bindings. The K/M pairs are
  320/10240, 10240/4, 10240/320, and 2560 with M48, M128, or M512.
  Require four output rows per workgroup, WG256 and fixed subgroups of
  16 or 32 lanes. Other shapes, subgroup configurations and epilogues use
  their existing pipeline.
- **Contract** Reuse the four weight addresses across K iterations and
  place each subgroup's four partial sums together. Preserve the K values
  assigned to each lane, the full-subgroup reduction order, bindings and
  dispatch geometry. With underfilled subgroups, elect a writer in each
  subgroup and read every partial sum. Keep 4 KiB of workgroup storage to
  accommodate any subgroup packing.
- **Validation and removal** Compare real BF16 weights with the unmodified
  shader and a Float64 reference. Check actual dispatch and cache selection
  in the normal and profile providers, and compare the Wasm64 public
  matmul outputs. Remove this patch when upstream uses equivalent row
  addressing and subgroup reduction.

## Paired BF16 loads for compact single-column matvec

- **Patch** `ggml-webgpu-bf16-paired-matvec.patch`.
- **Scope** Extend the compact BF16 pipeline when both inputs have aligned
  vector strides and offsets. Keep its scalar path for other layouts.
- **Contract** Decode two BF16 weights from each aligned 32-bit word and
  combine two independent F32 accumulators per lane. The accumulation order
  can change. The 320/10240 shape uses 128 lanes and 2 KiB of shared memory.
  Aligned K2304 projections use 128 lanes for M24/M32 and 64 lanes for M384.
  Their misaligned bindings use the ordinary matvec.
  The weight format, output tiling, dispatch count, and storage bindings stay
  the same.
- **Validation and removal** Check shader cache separation and actual dispatch
  for aligned and misaligned inputs. Compare both kernels with Float64 dot
  products and check disjoint input/output ranges of a shared GPU buffer.
  Remove when the upstream path handles paired BF16 loads equivalently.

## Paired BF16 loads across a few projection columns

- **Patch** `ggml-webgpu-bf16-few-column-matvec.patch` against llama.cpp
  b12986. Apply after the independent BF16 decode groups and subsequent
  matvec and shader overlays in the normal and GPU profile modes.
- **Scope** Apply to K8192/M260 with two to four activation columns,
  BF16 weights, F32 input and output, and the aligned, disjoint bindings
  and subgroup capabilities of the logical SG32 single-column variant.
  Explicit precision, scales, fused epilogues and batched matrices use
  their existing selection.
- **Contract** Load each paired BF16 word once for the group of columns.
  Preserve each column's two F32 accumulation chains, logical lane order,
  subgroup reduction, strides and four-row tile from the single-column
  kernel. Use one dispatch with the existing buffers and uniform layout.
- **Alternative and removal** Use the cooperative shader for short columns.
  Remove the overlay when upstream offers equivalent sharing and layout.
  Check encoder admission and distinguish the cached variants by column count.
  Compare the production shader with independent single-column dispatches and
  the cooperative shader using real BF16 weights. Physical-device throughput
  requires measurement.
- **Wider batches** `ggml-webgpu-bf16-wide-short-columns.patch` applies after
  the BF16 and Q6_K column-sharing overlays. It admits five to eight columns
  to the same paired kernel only when the aligned, disjoint bindings and
  existing shape and precision checks pass. All other wider projections use
  the existing matrix path. The kernel uses the same graph allocation and
  performs each column's single-token F32 calculation with a shared load.
  Check normal and profiling admission and compare the emitted shader to
  single-column results at every added width. Review the column cap and
  dispatch family selection when updating llama.cpp.

## Packed Q6_K vocabulary projection across a few columns

- **Patch** `ggml-webgpu-q6-vocabulary-few-columns.patch` against llama.cpp
  b12986. Apply after the packed Q6_K and the independent BF16 few-column
  overlays, which supply the common column writer and admission plumbing.
- **Scope** Use K2048/M248320, two to four F32 activation columns, F32
  destination, and fixed logical SG32 in WG128. Require complete Q6_K blocks,
  aligned activation rows, disjoint bindings and one matrix. Explicit precision,
  scales and fused epilogues retain their existing path.
- **Contract** Reuse packed weight loads and conversion of their six-bit
  integers across columns. Use the packed F32 single-column lane, multiply/add,
  and subgroup reduction order independently for each column. Preserve the
  weight layout, existing output rows, buffer bindings and uniforms.
- **Alternative and removal** Use the cooperative matvec, whose reduction
  order can produce different low bits. Remove this overlay when upstream
  provides equivalent packed decode reuse. Exercise encoder admission, replay
  the emitted shaders with actual packed weights and separate single-column
  dispatches, and confirm physical-device throughput on a published build.
- **Wider batches** `ggml-webgpu-q6-vocabulary-wide-short-columns.patch`
  applies after the BF16 wide-column admission patch. Five to eight columns
  can use the same F32 kernel and share the original packed weights. The
  encoder checks activation alignment and binding separation. It keeps the
  existing matrix path on devices using a hardware subgroup matrix or an MMVQ
  single-column decode. The matrix path's F16 staging can produce different
  results from the sequential F32 matvec.

## Unrolled paired BF16 K8192 decode

- **Patch** `ggml-webgpu-bf16-k8192-unroll.patch` against llama.cpp b12986.
  Apply after the BF16 and Q6_K few-column changes to the accumulator template.
- **Scope** K8192/M260, BF16 weights, one F32 activation column and output,
  fixed logical SG32/WG32, using the existing paired kernel's layout checks.
- **Contract** Advance four pairs per loop while preserving the F32 low and
  high accumulation chains in lane order. The tile, subgroup reduction,
  bindings and weight layout are unchanged.
- **Wider row tile** `ggml-webgpu-bf16-k8192-eight-rows.patch` applies after
  the unrolled kernel and HC projection epilogue. Each workgroup streams
  eight outputs in two four-row groups from the original weights and shares
  each F32 activation load. The final four rows skip the second group. The
  fused and unfused projections take their dispatch geometry from the selected
  pipeline to preserve the same coverage and reductions.
- **Alternative and removal** Use the ordinary paired BF16 loop. Compare the
  emitted shaders with real BF16 weights, and check physical-device throughput
  independently. Remove when the upstream paired kernel provides equivalent
  loop scheduling for this shape.

## Four-row BF16 K2048 decode accumulator

- **Patch** `ggml-webgpu-bf16-k2048-four-rows.patch` against llama.cpp b12986.
  Apply after the common matvec templates in both WebGPU recipes.
- **Scope** K2048/M12288, one contiguous F32 column and output, ordinary
  row-major BF16 weights, WG256 and a fixed reported subgroup width of 32.
  Explicit precision, input scaling, and overlapping source ranges use the
  existing kernel.
- **Contract** The four F32 accumulators use the original sequence of K
  terms and the ordinary subgroup reduction. The BF16 payload, bindings,
  uniform layout and dispatch geometry are preserved.
- **Validation and removal** Compare the emitted WGSL with real BF16
  weights and confirm the speed on physical devices. Remove the overlay
  when upstream offers equivalent row accumulation.

## Fused narrow HC projection, scale and SiLU

- **Patch** `ggml-webgpu-hc-projection-epilogue.patch` against llama.cpp b12986.
  Apply in the normal and GPU profile recipes after narrow BF16 and Q8 matvec
  selection and the BF16 K8192 loop unroll.
- **Scope** K8192/M260 with BF16 or Q8_0 weights, one F32 activation column and
  the existing four-row subgroup kernel. Match the scale and SiLU of its
  256-row prefix. Require the projection and scale to share an allocation and
  the scaled and activated outputs to be disjoint ranges of a common buffer.
- **Contract** Write all 260 scaled rows and the separate 256 activated rows.
  Preserve the original matvec selection and both output addresses. Validate
  binding bounds and refresh the graph after a cold optional pipeline attempt.
- **Alternative and removal** Keep the original projection, scale and SiLU
  dispatches. Remove this overlay when upstream provides the equivalent
  two-output epilogue and placement checks. Validate the encoder, the emitted
  shader against the three original kernels, and physical-device throughput.

## Fused single-token HC gate and stream mix

- **Patch** `ggml-webgpu-hc-pre-mix.patch` against llama.cpp b12986.
  Apply after the single-token HC projection epilogue.
- **Scope** Match a BF16 or Q8_0 K256/M8192 projection, its private four-stream
  reshape, and the F32 gated mix for a single token. Use the existing
  fixed SG16 or SG32 matvec geometry, with 64 lanes per workgroup for BF16
  and 128 for Q8_0.
- **Contract** Preserve the lane accumulation, subgroup reduction and
  HC mix arithmetic. In the Q8_0 path, unpack four signed weights at a time
  and accumulate all eight products in the original order. Read four gate rows
  for each output coordinate and write the mixed result directly. Leave the
  graph's allocation order intact.
  Check overlap, external readers and weight format after optional pipeline creation.
- **Alternative and removal** Use the separate projection and mix. Validate
  with real BF16 and Q8_0 weights and the original emitted shaders. Remove the patch
  when upstream provides an equivalent fused path.
- **Paired coordinates** `ggml-webgpu-hc-pre-mix-paired.patch` extends the
  single-token BF16 path on fixed SG32 devices that support 128 invocations.
  Each subgroup shares the activation pair between adjacent coordinates
  and computes the four gate rows per coordinate in the original order.
  The 2,048-coordinate projection uses 256 workgroups instead of 1,024.
  Weight layout, scratch allocations, and F32 operation order are preserved.
  The original fused tile remains available on devices with lower limits or
  after a pipeline rejection. Test produced shader outputs, partial subgroups,
  and the dispatch grid. Remove when upstream has equivalent shared loads.
- **Prefill fusion** `ggml-webgpu-hc-prefill-mix.patch` covers 16–128 input
  columns for the same BF16 projection and stream mix, with default
  projection precision and disjoint aligned bindings. Map each four-row
  accumulator to one coordinate across the four streams. Keep the packed
  prefill kernel's F16 staging and ordered F32 accumulation. Write the
  mixed result directly and retain the existing graph allocations.
  Use a K128/N16 tile with 12 KiB of workgroup storage for 33–48 columns and
  a K256/N32 tile with 32 KiB for the other admitted widths. Device limits,
  external readers, subgroup matrices and a rejected pipeline retain the
  separate projection and mix. Validate the emitted shaders against
  both operations and remove this patch when upstream provides equivalent fusion.

## Packed F32 register tiles for long-K prefill

- **Patch** `ggml-webgpu-f32-packed-prefill.patch` against llama.cpp
  `c212d25ad`.
- **Scope** Use a K64 tile with aligned, non-overlapping weights and F32
  activations, 16 to 128 columns, and a single batch. The four-row tile at
  K10240/M4 supports F32 and BF16 weights with 4,608 B of workgroup storage.
  The standard tile requires 8 KiB. The F32 weight shapes are K4608/M64,
  K2304/M128, K2048/M256, K2560/M48, K2560/M512, and K5120/M48.
  The BF16 shapes are K10240/M320 and K2560 with M48, M128, or M512.
  The matvec and subgroup-matrix paths keep their own selection.
- **Contract** Stage four adjacent half values together and accumulate the
  four output rows as a vector in ascending K order. Keep the existing
  rounding to F16, F32 accumulation, workgroup grid, bindings, and output
  layout. For BF16, one aligned pair of u32 words supplies four weights
  before rounding. The extra storage is per-workgroup. No extra device
  buffer is required. Cache the selected packed variant separately.
- **Validation** Check production dispatch and cache selection with both
  provider configurations, shapes on the dispatch boundaries, and workgroup
  storage limits. Replay packed and stock shaders with real F32 and BF16
  weights, compare the output bits and an independent rounded-input inner
  product, and exercise the normal Wasm64 ABI with aligned and unaligned
  views. Physical-device speed is workload-dependent.
- **Alternative and removal** Use the K8 register tile. Remove the patch when
  the upstream register-tile implementation provides equivalent packing or
  a faster path with the same rounding and layout behavior.

## Independent dense Q8_0 and BF16 decode groups

- **Patch** `ggml-webgpu-dense-decode-groups.patch` against llama.cpp
  `7dca4a8daa`. Apply after the independent subgroup and paired BF16
  accumulator overlays. The normal build applies
  `ggml-webgpu-q8-rows-context-normal.patch` first to share the profiling
  build's Q8_0 pipeline key and row metadata.
- **Scope** Use eight output rows per subgroup in the 128-lane Q8_0
  K320/M10240 projection. For contiguous BF16 with aligned operand offsets,
  use four rows per subgroup in K320/M10240, K10240/M320 and K2560/M512.
  The first BF16 shape uses 64 invocations. The other two preserve their
  four-row dispatch grid. Require a single token, F32 input and output,
  and ordinary matvec without input overlap or a fused epilogue.
- **Contract** Reuse packed Q8_0 and paired BF16 loads with F32
  accumulation. A reported maximum subgroup width of 16 or 32 sets the
  logical width. The minimum must be at least eight. Virtual lanes cover
  shorter actual subgroups. F32 addition order can change. Dispatch decisions
  include the output rows from every subgroup. The Q8_0 diagnostic reports
  the selected layout in automatic mode and keeps each forced variant's row
  count. Use the existing allocations and bindings.
- **Alternative** Use the current cooperative reductions for these shapes.
- **Validation and removal** Cover the exact row counts, subgroup and
  alignment fallbacks in native provider tests. Compare the emitted code
  with independent reference products and use software GPU timestamps for
  comparison. Physical-device throughput requires measurement. Remove the
  patch when upstream supplies equivalent kernels and dispatch geometry.

## Paired IQ3_S expert decode projections

- **Patch** `ggml-webgpu-iq3s-coacc.patch` against llama.cpp `7dca4a8daa`.
  Apply after the independent indexed matvec and checked binding overlays.
- **Scope** Pair adjacent IQ3_S indexed matvecs at K2560/M640 with ten
  routes and one token. Both use the same broadcast F32 input and top-k ID
  view. Require both independent matvecs to select the same fixed width
  of 16 or 32 and all six ranges to be disjoint checked storage bindings.
- **Contract** Share activation loads across the two accumulators and keep
  both original outputs. Reuse the existing weights and buffers, including
  the exact top-k span of a larger sort result. Keep one optional pipeline
  per subgroup width. Revalidate the plan after a cold attempt and use the
  ordinary route if admission fails or validation rejects the pipeline.
- **Validation and removal** Exercise real top-k layout, large single
  bindings, view offsets, aliases, cold rejection and graph splits in the
  native provider. Compare the generated shader against numerical and timing
  replay. The software GPU runs use smaller expert storage banks and do not
  verify physical SG32 performance. Remove this overlay when upstream can
  share the input with the same binding and graph contracts.

## Live grids for 512-expert prefill

- **Patch** `ggml-webgpu-wide-expert-live-grid.patch` against llama.cpp
  `7dca4a8daa`. Apply after the grouped expert and indirect dispatch patches.
- **Scope** IQ2_S, IQ3_S and IQ3_XXS K2560/M640 gate and up projections,
  plus IQ4_NL K640/M2560 down projections. Use 512 experts, ten slots,
  39–128 input tokens and the existing 128-row K32 grouped tile. Require
  aligned contiguous weights in one binding and vec4-aligned per-slot
  activations for IQ4_NL.
- **Contract** The existing gather counts populated descriptors and writes
  the indirect grid. Reuse the optional 12-byte argument buffer, main
  shader, weight placement, scratch, and dispatch ordering. Use direct
  dispatch while optional allocation is uninitialized, pending or rejected.
  Grid bounds and device limits remain enforced.
- **Alternative** Keep the direct upper-bound grid for these projections.
- **Validation and removal** Check the allocation lifecycle and grid caps
  in both native provider modes. Compare the recorded gather and main
  shaders against reference output with mixed and empty routes. Software
  GPU timing uses synthetic routing. Remove when upstream dispatches
  populated descriptors for these layouts with equivalent fallbacks.

## Packed output rows for IQ1 expert prefill

- **Patch** `ggml-webgpu-iq1-prefill-row-vectors.patch` against llama.cpp
  `7dca4a8daa`. Apply after the grouped expert row-vector overlay.
- **Scope** IQ1_S and IQ1_M on the single-weight-binding, 128-token grouped
  K32/M128 path for K2304/M2304 expert projections with 128 experts and
  eight routing slots. The existing layout and workgroup limits still
  control selection.
- **Contract** Use the existing packed row staging and vector accumulator.
  Preserve the gathered routes, bindings, parameters, grid, and shared
  memory capacity. Incomplete batches and other tile or binding layouts
  retain their earlier selection.
- **Alternative** Use the existing scalar row accumulators on the grouped tile.
- **Validation and removal** Check selection and fallbacks in both provider
  modes. Compare all outputs from emitted shaders with identical synthetic
  routing and sample independent GGML-decoded values. Software GPU timing
  covers a prefix of the grid. Remove when the upstream tile uses equivalent
  staging for both formats.

## Narrow Q8_0 decode with one subgroup per workgroup

- **Patch:** `ggml-webgpu-q8-narrow-decode-subgroup.patch`, against llama.cpp `7dca4a8daa`.
- **Scope:** Q8_0 × F32 to F32 for K10240/M320, K8192/M256 and M260, or K2560/M512 and M640, with one output column, one batch, and fixed subgroup width 16 or 32. Use the existing independent accumulator and packed Q8_0 reads. Preserve the checks for source overlap, integer dot products and fused epilogues.
- **Contract:** A single subgroup computes four rows, keeping the cooperative dispatch grid. The smaller group eliminates the workgroup reduction and shared scratch. Bindings, weights and uniforms keep their layout. The order of F32 reduction changes.
- **Validation and removal:** Check fixed-width selection, adjacent shapes, dispatch geometry and cache reuse. Compare emitted shaders against an independent Q8_0 decode and F64 inner product. Physical device throughput needs a separate comparison. Remove when upstream provides equivalent narrow projection scheduling.

## Direct columns for four-row long-K prefill

- **Patch:** `ggml-webgpu-packed-direct-columns.patch`, against llama.cpp `7dca4a8daa`.
- **Scope:** Inside the aligned packed K10240/M4 route, use the direct shader for 97 to 128 columns. Both F32 and BF16 weights are supported. The host bindings, workgroup geometry, batch limits and fallback selection are shared with the packed path.
- **Contract:** Each lane writes one four-row column after traversing K in order. The shader materializes the binary16 representation using the same conversion as the tiled path and widens it for F32 accumulation. The BF16 loader reuses values that are exactly representable as normal binary16.
- **Memory and cost:** The direct path has no workgroup staging or barriers and adds no GPUBuffer, dispatch, or runtime probe. It trades shared reuse of weights for repeated reads. Physical-device throughput depends on caching and load coalescing.
- **Validation and removal:** Verify cache separation across the 96/97-column boundary and CPU-referenced replay of the normal and profile shaders. Remove when upstream provides equivalent direct projections.

## Four-row F32 matvec scale/sigmoid epilogue

- **Patches:** `ggml-webgpu-f32-matvec-epilogue.patch` and `ggml-webgpu-f32-matvec-epilogue-profile.patch`.
- **Scope:** Only dense F32/F32/F32 matvecs with K1..16384, M4, N1 and batch1, followed by SCALE, SIGMOID and SCALE, are eligible. No model branch or new public API is added.
- **No-patch alternative:** retain the existing matvec plus the existing three-operation scale/unary/scale fusion, for two dispatches in total.
- **Contract:** retain the original dot arithmetic, row assignment, reduction and workgroup geometry; append the three existing epilogue expressions only at the final store. Require graph use-count/callback visibility checks and all input/output payload and aligned binding ranges to be disjoint. A dead matvec allocation may be reused by the final output. Unsupported graphs, buffers, limits and kinds retain existing fallback.
- **Ownership and cache:** the default-none key and sixteen parameter words retain their original behavior. A distinct typed epilogue key carries no coefficients; four copied coefficient values extend only the fused path to eighty bytes. Check the actual uniform arena slot and legacy 128-byte binding. Buffer facts are local to one admission attempt; no permanent capability cache, runtime probe or timing resource is introduced.
- **Integration:** append a checked normal/profile source stage after the existing final stages, with a dedicated embedded main and canonical accumulator/declarations. Keep vendor sources, other dtype shaders and the generated public ABI unchanged. Profile diagnostics keep the default-none path.
- **Validation and limits:** source-bound graph/gallocr, physical range, factory/cache, params and full translation-unit tests cover admission and fallback. Private software comparisons informed this candidate; they do not establish model, target-device or cold-start improvement. Actual runtime correctness and performance remain separate gates.
- **Removal:** remove the stage and its provenance/build/tests when upstream supplies the equivalent fusion or the owner drops the specialization. Re-review graph fusion, allocator reuse, binding rebasing, parameter staging, factory keys and canonical shader arithmetic after upstream updates.


## Wide short-K Q8_0 prefill rows

- **Patch:** `ggml-webgpu-q8-wide-output-rows.patch`, against llama.cpp `7dca4a8daa`.
- **Scope:** Contiguous Q8_0 × F32 to F32 with K320, M10240, N128 and one output batch inside the existing paired-tile selector. Require 10,240 bytes of workgroup storage and retain the existing subgroup-matrix and source-overlap exclusions.
- **Contract:** The existing paired shader stages 128 output rows in place of 64, sharing each activation tile across more rows. The K32/N32 tiles, 64 invocations, arithmetic order, parameter layout and storage bindings stay the same. The 320-workgroup dispatch has its own pipeline cache mode and profile label.
- **Alternative and removal:** The existing 64-row tile works through the same public interface. Remove this selector when upstream provides equivalent geometry. Recheck activation staging and geometry after upstream changes.
- **Verification:** The provider tests cover the shared storage threshold, adjacent projection shapes, token count, offset and cache reuse. Synthetic Dawn/Vulkan comparisons with an independent scalar reference cover numerical behavior. Device and end-to-end model timings need separate measurement.

## Ordinary short-K Q6_K workgroups

- **Patch:** `ggml-webgpu-q6-short-workgroup.patch`.
- **Scope:** Reuse the existing short-workgroup helper for ordinary Q6_K x F32 single-column matvecs with complete 256-element blocks through K4096. Indexed Q6_K keeps its existing workgroup. The shared helper retains all shape, subgroup-range, device-limit, MMVQ and overlap guards.
- **Integration:** `runtimes/llama-cpp/tools/recipe.ts` appends a checked header-only stage after the F32 matvec epilogue. Record actual patch identities; provenance records the final normal/profile headers separately. Existing cache keys already include workgroup width.
- **Numerics and limits:** preserve the upstream decoder, dot order, reduction source, four-row tiling, parameters and dispatch grid. A different workgroup may change subgroup reduction topology, so source identity alone does not guarantee bit equality. Authored finite standalone checks use an independent upstream-dequantized Float64 oracle, full-output and input/guard validation, and separate same-workgroup controls. Software Vulkan measurements do not establish Windows, macOS, model-quality or end-to-end speed gains.
- **No-patch alternative:** retain the upstream 256-lane workgroup, including its idle lanes for these short inputs, or wait for upstream tuning.
- **Removal:** remove this stage and its metadata/tests when upstream supplies the required generic short-input selection, or when the owner withdraws it. Reassess at every upstream pin change.

## Paired-half shared storage for Q4 prefill

- **Patch:** `ggml-webgpu-quant-half-pairs.patch`.
- **Scope:** Only ordinary Q4_0/Q4_K x F32 to F32 matrices with N>=5, complete quantization blocks, no source overlap and no subgroup-matrix path are eligible. Keep the reviewed TK32, 4x4 register tiles and 8x8 workgroup geometry; other geometry, dtype, indexed and matvec paths retain canonical shaders.
- **Contract:** store adjacent half values as whole shared-memory pairs, load them into private pairs, and accumulate the two products in ascending K order. Preserve global scalar activation loads, packed weight decoders, F32 dequantization before conversion to half storage, output stores, two barriers per K tile, 4096-byte shared memory, bindings, sixteen uniform words and host dispatch. A typed mode selected before lookup participates in cache equality/hash and profile labels; no shape-sized cache key or runtime probe is added.
- **Integration:** append a checked shader-library stage after the Q6 selector, copy the pinned templates into an isolated preparation tree and generate a dedicated embedding with the canonical emitter. Keep vendor and canonical embeddings unchanged, report actual normal/profile compiled copies separately.
- **No-patch alternative:** retain canonical scalar shared storage or wait for an upstream equivalent. No supported runtime setting provides this code-generation choice.
- **Validation and limits:** complete-source native factory/cache/fallback/grid checks establish the host selection contract. Shader numerical checks establish a separate property. Finite authored GPU checks and software measurements are separate evidence; they do not establish physical peak memory, cold-start cost, model quality or Windows/macOS speed. Preserving source arithmetic is not a universal compiler bit-equivalence guarantee.
- **Removal:** remove this stage, embedding and associated build/provenance/tests when upstream supplies an equivalent or the owner drops it. Re-review dequantization precision, half conversions, pair ownership, geometry, keys and emitter/preprocessor contracts on upstream changes.

## Direct aligned mapped reads in Emdawn

- **Patch:** `ggml-webgpu-direct-mapped-read.patch`.
- **Scope:** Under `__EMSCRIPTEN__`, mapped tensor reads with zero local byte offset and four-byte size alignment use the pinned Emdawn `ReadMappedRange` API to copy directly into the final caller destination. Native builds and unaligned ranges retain pointer mapping plus memcpy.
- **Contract:** preserve source range rounding, staging allocation, mutex, command submission, map completion wait and successful Unmap. The destination is not retained asynchronously. Direct-copy failure unmaps then aborts without retrying through the old path. No shader, binding, uniform, dispatch, public ABI or checkpoint policy changes.
- **Integration:** append a checked normal/profile CPP-only stage after paired-half preparation. Report actual final compiled copies; the existing preparation CLI and CMake dependencies retain the pinned Dawn-header contract. Keep the upstream checkout untouched.
- **No-patch alternative:** retain Emdawn's pointer-returning mapping API and its temporary Wasm allocation/copy, or wait for an upstream equivalent.
- **Validation and limits:** exact inverse/source checks, both preprocessor arms in the actual-getter queue model, all byte offsets/tails, guarded destinations, ordering and error cleanup cover the source contract. Pinned SDK checks and small Wasm proofs are separate from full-runtime/browser validation. Removing a temporary does not shrink an already-grown Wasm linear memory; no physical-peak, TTFT or target-device speed guarantee is made.
- **Removal:** remove this stage and its build/provenance/tests when upstream or the pinned SDK provides equivalent direct behavior, or the owner drops it. Re-review mapped-range alignment, status/Unmap semantics and SDK implementation on updates.

## Wider-M paired-half Q4 prefill tiles

- **Patch:** `ggml-webgpu-quant-wide-m.patch`.
- **Scope:** Within every existing paired-half Q4_0/Q4_K x F32 prefill guard, select TM8/TN4 only when M>=64, M is a multiple of 64 and N>=32; otherwise retain TM4/TN4. Q6_K reuses C8 only for complete K256 blocks with the same base/type exclusions, positive output batch axes and total C8 grid `(M/64)*ceil(N/32)*batch2*batch3>=8`; a saturating predicate avoids overflow. Other Q6 cases retain scalar, with no Q6 C4 admission. Preserve complete quantization blocks and all dtype, overlap, subgroup-matrix and base-geometry exclusions. No model, OS or GPU-vendor condition is added.
- **Contract:** a third typed shared mode uniquely identifies the wider geometry before cache lookup and participates in existing equality/hash. Derive shader selection, TILE_M, profile label and decisions from that same mode. The existing host grid helper consumes those decisions for 64x32 output tiles. Reuse the paired embedding, ascending K arithmetic, decoders/global access expressions, TK32, WG64, two barriers and sixteen-word uniform ABI. Shared storage is 6144 bytes and each invocation has 32 scalar accumulators; no parameter, weight or readback buffer is added.
- **Integration:** append a checked header-only stage after direct mapped read. Preserve canonical, four-row, indexed, matvec, F32 small-M and other quantized fallbacks and other guarded fallbacks. Report actual final normal/profile compiled copies and the reused embedding identity.
- **No-patch alternative:** retain the four-row geometry or wait for upstream tuning.
- **Validation and limits:** actual normal/profile factory/cache/grid/source equivalence, ownership and pinned-header syntax are source/native gates. Finite authored software checks are separate from full runtime/model/hardware validation. Small-K and small-grid speed, cold compilation cost, physical peak and Windows/macOS improvements remain unmeasured; no additional K threshold is inferred from untested cases.
- **Removal:** retire this stage and its build/provenance/tests when upstream provides equivalent generic selection or the owner drops it. Recheck geometry, memory limits, per-row arithmetic, pair ownership and key/grid coupling on updates.

## Wider K tiles for indexed prefill

- **Patch:** `ggml-webgpu-indexed-wide-k.patch`.
- **Scope:** Allow K64 for indexed IQ4_NL with its existing F16 accumulation and for indexed NVFP4 with F32 accumulation. Require F32 input and output, at least 12 input tokens, and at least 8,448 bytes of workgroup storage. The K/M pairs are 1152/2304, 2304/2304, and 2304/512. Keep the original matrix-vector selection. Use K32 for this matrix path when the adapter reports vendor `apple` or the K64 requirements are unmet.
- **Contract:** Keep gather, workgroup grid, activation packing, K summation order, and accumulated precision. Include tile width in the actual pipeline cache key and distinguish it in profile labels. The sparse IQ4_NL column path remains active inside either tile width.
- **Validation:** Test adapter selection and the shape, token, storage and precision boundaries in both provider modes. Compare actual shader output, including sparse and dense column counts, using deterministic inputs and local samples of packed model weights. Software WebGPU timing covers the isolated tile. An isolated K32/K64 comparison on a physical adapter is pending.
- **Removal:** Remove when upstream supports equivalently fast indexed prefill for these layouts without changing precision or fallback behavior.

`ggml-webgpu-indexed-wide-k-apple.patch` applies the Apple rule after indexed tiling is configured in the ordinary and profiling recipes. In a long-prompt comparison between runtime versions on an Apple `metal-3` adapter, the K64 shader took more GPU time at matching dispatch grids. K32 lowers workgroup storage from 8,448 to 4,352 bytes for these tiles. The paired Q4_K and Q4_0 selections keep their own rules. Revisit the Apple rule when an isolated physical-adapter comparison supports a faster tile.

## Sparse WebGPU attention masks

- **Patch:** `ggml-webgpu-flash-attn-sparse-mask.patch`.
- **Scope:** the F32-query, F16-cache scalar prefill tile can omit the
  attention products of masked rows when the graph declares a small bound on
  visible keys and the cache has at least 16,384 rows. Admission keeps the
  original 54-row tile geometry and requires full fixed-width 16- or 32-lane
  subgroups at execution. The mask supplies the actual visibility for every
  key. No global buffer or scratch reservation is added.
- **Behavior:** the shader loads the existing K/V tiles. It checks for inputs
  that could make hidden products significant, including nonfinite values,
  overflow and signed-zero accumulation, and runs the original operations
  where necessary. If the optional pipeline is rejected, use the usual scalar
  attention kernel. Check the original input shapes and bindings again after
  the first pipeline attempt before encoding the dispatch.
- **Validation:** native recorders exercise admission, cold binding changes,
  fallback, and warm reuse. Software WebGPU replays emitted WGSL with scattered
  and consecutive masks, including exceptional inputs. This is a checked
  downstream specialization of the pinned provider, with the original build
  profiles retaining the same shader inputs and ABI.
- **Removal condition:** upstream supports equivalent sparse scalar attention
  on the covered devices and passes the numerical and performance comparisons.

## Mask tile selection for long scalar Flash Attention prefill

- **Patches:** `ggml-webgpu-ranked-prefill-template.patch`,
  `ggml-webgpu-ranked-prefill.patch`, and `ggml-webgpu-ranked-prefill-256.patch`
  against llama.cpp `78ab1ed222`, in both
  WebGPU modes after the sparse-mask and partial-subgroup overlays.
- **Scope:** The 4-query by 54-key scalar tile with 256-wide F32 queries and
  output, F16 K/V, 16 query heads, 2 K/V heads, and one stream. Admit 32 to
  256 queries and 8,192 to 32,768 keys on fixed subgroup widths of 16 or 32.
  Require checked tensor bindings and the existing sparse visibility hint.
- **Contract:** The GPU classifies the live mask and selects the ordinary or
  the indexed attention dispatch. The indexed route scans F16 K/V for
  nonfinite values and retains tile order and the existing exceptional-value
  arithmetic. The initial scratch is 702,464 bytes. An eligible wider layout
  can expand it after submission to at most 1,402,112 bytes. Pending and
  rejected expansions retain the initial allocation and fall back to stock
  for larger layouts. The two scratch buffers can temporarily occupy
  2,104,576 bytes while queued work retains the original allocation. Pass
  boundaries separate writes to indirect arguments from their consumption.
  No host readback or wait participates in selection. `ggml-webgpu-ranked-prefill-post-submit.patch`
  queues the first eligible ordinary batch before creating resources, so the
  driver can overlap preparation with that batch. Unsupported resources and
  layouts use the existing path. Terminal device errors remain visible to the
  caller even when the first eligible batch is the last batch in the graph.
- **Validation and removal:** Verify the five dispatches, ordinary fallback,
  consecutive operations, scratch growth and allocation rejection, and
  profile timestamp bounds in both providers.
  Software WebGPU replays cover scattered masks, exceptional values and
  partial subgroups. On physical Apple SG32, four isolated 256-query sparse
  attention comparisons matched stock bit for bit. Full-model timing and
  quality require separate validation. Remove the overlays when upstream
  selects equivalent work directly from the mask with the same arithmetic
  and fallback.

The GPU Profile kernel timing mode adds a 16-byte selector result with
aggregate counts and the chosen route after the dispatch grids. The selected
operation copies those counts before another operation can reuse the buffer.
The existing timestamp readback reports the sample and its coverage. Prefill
attribution associates those samples with native ubatches and encoded passes.
The standard recipe and production scheduling mode use the 36-byte selector.
Remove the profile overlays when upstream provides equivalent telemetry.

The GPU Profile factory accepts `bicoreWebGpuProfileMode: 'production'` at
initialization. It uses the ordinary WebGPU scheduling and guarded decode
providers with resources available to a host-side pass observer. The default
factory mode collects kernel timings. Hosts can check
`bicoreWebGpuProductionProfilingVersion` on the initialized module to confirm
that the factory supports the production schedule option.

`ggml-webgpu-ranked-prefill-pair.patch` lets two query heads share the K/V
loads for an indexed prefill tile. It keeps four query rows per head and
uses eight complete subgroups in each workgroup. Two packed u32 words hold
each four-half K/V chunk in workgroup storage. The F16 bits, row padding,
storage capacity, and arithmetic are preserved. The additional 12-byte
indirect argument buffer lets a workgroup with incomplete subgroup coverage
request a replay of the existing indexed attention before the next graph
operation. Keep the original indexed path when paired resource preparation
fails or the device limits do not admit the larger workgroup. GPU Profile
route counts continue to describe the mask decision. The paired and replay
passes have separate names, and a recorded pass can have a zero-work grid.
Remove the paired overlay when upstream provides equivalent K/V reuse with
the same arithmetic and partial-subgroup coverage.

On Apple fixed SG32 with 32 query rows and 8,192 key rows, the paired
selector also admits binary masks up to 90% density when every query group
occupies at most 40 tiles. This extension requires the prepared packed pair
and its dense stock fallback. It preserves the finite scan and indexed
replay and fits the existing uniform slot. Keep the 75% crossover on other
shapes or when the packed pair is unavailable. Recheck both density limits
and the per-group bound when updating the mask index or paired kernel.

`ggml-webgpu-ranked-prefill-midcontext.patch` applies after the ranked
prefill and production-profile overlays. It admits 128 query rows with
4,608, 6,144, or 7,424 physical key rows on Apple fixed SG32 when the
operation has the 2,051-row visibility hint and the packed pair supports
the checked bindings and launch limits. The existing selector uses the
75% crossover. Dense or unsupported masks run the stock kernel, and
incomplete paired workgroups retain the indexed replay. Stock is used
while paired resources are pending or rejected. The measured shapes bind
100,096 to 160,256 bytes of the initial 702,464-byte scratch. They can
initialize the existing scratch and argument buffers earlier in a session
without growing their reservations. On physical Apple SG32, all nine isolated
masks matched the same-width stock result. The cases include both sides of
the 75% boundary and NaN in V. Sparse masks measured 1.74–2.14× across
both timing orders. Full-model time, first-use pipeline cost, resident
memory and generation require separate measurements.
Remove this admission overlay when upstream handles the same layouts
without the downstream selector and its fallbacks.

`ggml-webgpu-ranked-prefill-octet.patch` optionally substitutes a packed
half-tile kernel for the paired attention pass. On Apple fixed SG32 with
32 query rows and at least 16,128 key rows, or 64/128 query rows and at least
17,664 key rows, it uses the same selector,
arguments, bindings, and indexed replay. It requires 23,056 bytes of
workgroup storage. A pending or rejected compile uses the paired kernel.
The compilation request is issued after a graph is submitted. Verify the
retained dispatch and replay, threshold, and compile rejection with the
native recorder. Physical comparisons matched the paired result in both
timing orders for scattered masks at 32/16,128, 64/17,664 and 128/17,664
query/key rows, with shorter GPU time; the compact 128-query control also
matched. The 8,192-key comparison had incomplete clock evidence and remains
paired, as do 256-query batches and other widths. These isolated comparisons
do not establish model prefill time.
Remove the overlay when upstream provides equivalent packed reuse.

`ggml-webgpu-qsa-private-output.patch` optionally keeps the running output in
registers for single-query, finite-cache attention on Apple fixed SG32. It
retains the existing D256, 16 query heads / 2 KV heads, exact scale 1/16,
visible-row upper bound 2,051 and physical finite-cache contract, and requires
16,384–32,768 key rows aligned to 32, WG256, 25,872 bytes of shared storage and
eight storage bindings. The selector keeps the existing actual-tile density
test and requires both K and V proofs. Dense or poisoned inputs use the ordinary
split. A workgroup checks eight complete physical SG32s before computing; a
rejected topology requests complete ordinary replay before the unchanged reduce.
The output arithmetic and physical tile order match the measured private-output
variant. Compile or replay-resource rejection retains the existing finite kernel.
The five-dispatch route adds no host readback or warm wait. Its separate 12-byte
replay arguments cannot alias the candidate's indirect input; retaining both old
and new selectors adds at most 36 bytes of GPU argument storage. The existing
typed indirect plan retains each buffer/offset pair for normal replay. Verify
selection, optional rejection, argument ownership, repeated queued operations,
captured replay and raw-restore invalidation with the native recorder, and
topology rejection with a real WebGPU implementation. Physical 16,384-key
comparisons matched the existing result for scattered masks and for the
ordinary split selected when the live tiles were densely occupied. The
scattered comparison reduced the isolated attention-chain time in both orders.
Remove the overlay when
upstream provides equivalent exact register reuse and safe topology fallback.

## Eight-row indexed Q8 expert down projection

- **Patch:** `ggml-webgpu-indexed-q8-r8-admission.patch` against llama.cpp `78ab1ed222410777bc1431254de47f2fae04428f`.
- **Scope:** On Apple adapters with fixed subgroup width 32, select the 64-lane, eight-row projection for one-token Q8_0 down matvec with 512 input values, 2,048 outputs, 256 experts and eight routes. Require contiguous operands, default precision, no additional weight windows and nonoverlapping physical binding ranges.
- **Contract:** Reuse the existing weights and launch bindings. Retain the baseline's reduction with virtual zero contributions for the inactive lanes of its 256-lane workgroup. Standard and production-scheduled GPU Profile use the same selection. The kernel-timing profile uses the original projection as its comparison reference.
- **Validation:** Native recordings verify selection, resource overlap rejection, and diagnostic scheduling. On Apple Metal 3, repeated A/B from the same eight experts of the real GGUF used the emitted kernels and matched all 65,536 compared values. Physical end-to-end model timing remains separate from this isolated measurement.
- **Removal condition:** Upstream provides equivalent indexed geometry and reduction with the same bounds and fallback coverage.

## Indexed Q8 expert placement in GPU Profile

- **Patches:** `ggml-webgpu-indexed-q8-profile-shader.patch` and
  `ggml-webgpu-indexed-q8-profile-host.patch` against llama.cpp
  `78ab1ed222410777bc1431254de47f2fae04428f`.
- **Scope:** The kernel-timing GPU Profile compares the 256-lane,
  four-row reference with a 64-lane, eight-row candidate. Both consume the
  live Q8_0 expert bank, the selected experts, and F32 activations for
  the 512-by-2,048, 256-expert projection with eight selected rows.
- **Contract:** The candidate keeps the ordinary reduction's inactive
  contributions. An A/A baseline and the two opposing A/B orders use
  separate destinations from the actual graph output. Companion
  dispatches check subgroup mapping and compare output bits. The
  reference dispatch alone writes the actual graph output. The existing
  timestamp readback carries a 32-byte receipt. Scratch buffers total
  131,168 bytes. Standard and production-scheduled kernels use the
  ordinary selector and do not run the comparison.
- **Validation:** The native recorder covers execution order, scratch
  isolation, timestamp capacity, parameter slots, and fallback after an
  unsupported adapter or optional pipeline failure. Timing of the
  repeated projection describes the selected tensor, with elapsed
  generation measured separately.
- **Removal condition:** Upstream supports equivalent dispatch geometry
  and reduction behavior, or the diagnostic no longer serves a
  comparison the supported backend needs.

## Scalar attention on partial WebGPU subgroups

- **Patch:** `ggml-webgpu-flash-attn-tile-partial-subgroup.patch`.
- **Scope:** Scalar Flash Attention for the existing F32 destination contract,
  including the sparse-mask specialization, on the pinned llama.cpp provider.
  Retain the original tile body when every subgroup is guaranteed to have
  its advertised maximum population. Otherwise use actual active lane counts
  and dense invocation ranks to cover the complete score and output ranges.
- **Storage:** Keep the original per-invocation register bounds and binding
  layout. If a lane has extra score slots, recompute their score before forming
  the probability. If it has extra output chunks, retain their accumulators in
  the F32 destination. The graph creates a separate output from its live
  inputs, and one invocation owns each chunk from initialization to final store.
  This adds no buffer allocation, host synchronization, or dispatch.
- **Validation:** Replays of the emitted shaders against CPU references cover
  partial subgroups, fully populated subgroups, empty queries, and accumulation
  across successive tiles. The workgroup-uniform guard kept the original
  arithmetic on full subgroups. In an isolated software GPU comparison, the
  full-width dispatch took about 5% longer, and one initial pipeline creation
  took about twice as long. These measurements do not cover physical GPUs.
- **Removal:** Remove when upstream derives complete scalar score and output
  coverage from actual executing subgroup lanes.

## Paired Q4_K loads for indexed prefill

- **Patch:** `ggml-webgpu-indexed-q4-k-paired.patch`.
- **Scope:** Use K64 for indexed Q4_K x F32 to F32 at K/M 512/2048 or 2048/512. Require at least 12 input tokens and 8,448 bytes of workgroup storage. Lower limits, other dimensions and single-token matvec use their existing selections.
- **Contract:** Decode the low and high nibbles of a packed Q4_K word together. Each half uses its original scale and minimum, F32 dequantization and F16 rounding before the original ascending K accumulation. Reuse gather, tile grid, binding layout and cache key. Use a dedicated indexed shader declaration input and the `tk64_paired` profile suffix.
- **Validation:** Exercise both shape, token, storage and dtype boundaries through the normal and GPU-profile factories. Compare the emitted WGSL and deterministic packed-weight outputs. Isolated software WebGPU comparisons do not establish physical-adapter or model throughput.
- **Removal:** Remove when upstream supplies equivalent indexed loads with the same precision and compatible fallback behavior.

## Wider output-row tiles for indexed prefill

- **Patch:** `ggml-webgpu-indexed-wide-m.patch`.
- **Scope:** Use 64 output rows per workgroup for selected indexed matrices with F32 input and output and 128 input tokens. With 512 stored and ten selected experts, admit K32 for IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and Q4_K at K2560/M640 with broadcast input, and for IQ4_NL and Q5_1 at K640/M2560 with per-slot input. With 128 stored and eight selected experts, admit IQ4_NL and F32-accumulating NVFP4 at K2304/M2304 with broadcast input and K1152/M2304 with per-slot input for the already selected K32 or K64 tile. Require the matching I32 ID tensor, 64 compute invocations and at least 6,400 bytes of workgroup storage for K32 or 12,544 bytes for K64.
- **Contract:** Reuse WG64, the 32-slot gather, the existing sparse and grouped column assignments, ascending K accumulation and the original uniform and storage bindings. Include the row tile in the pipeline cache key and derive the shader, `_tm8` label and dispatch geometry from it. Keep the K32/K64 and indexed matvec selection rules.
- **Integration:** Apply one shader-library header stage in the normal and GPU-profile recipes. Reuse the existing indexed shader embedding and context limits. Keep upstream source untouched.
- **No-patch alternative:** Keep the existing 32-row indexed tile or wait for upstream tuning.
- **Validation:** Complete-provider native tests exercise the cache, exact shape and limit boundaries, grid and uniform layout for both K sizes and provider modes. They cover NVFP4 without F32 accumulation as a control. Independent CPU references and software WebGPU replay with sampled weight rows or experts cover sparse and grouped routing. Warm software measurements are limited to isolated dispatches. Physical-adapter and model first-token timing remain unmeasured.
- **Removal:** Remove the patch, recipe entry and tests when upstream provides an equivalent indexed tile without changing the numerical or fallback contracts.

## Paired Q4_0 blocks for indexed prefill

- **Patch** `ggml-webgpu-indexed-q4-0-paired.patch`.
- **Scope** Use a 64-row, K64 tile for single-binding indexed Q4_0 × F32 to F32 at K2816/M1408 with 48 or 128 experts, eight selected experts, 128 tokens and broadcast activation. Require contiguous, aligned root weights, matching I32 IDs, 64 invocations and 12,544 bytes of workgroup storage. Device features and tensor geometry determine eligibility.
- **Contract** Load two adjacent 18-byte blocks in nine aligned words. Preserve each block's F32 scale multiplication, F16 rounding before staging and ascending K accumulation. The existing K and row tile cache key identifies the variant. The existing host uses the selected row tile for its grid and keeps the 32-slot gather and buffer layouts.
- **Integration** Apply the checked normal and GPU-profile stage through the existing indexed shader embedding. Source selection and binding offset are derived from the existing WebGPU encoder. Ordinary placement and indexed matvec keep their current selection.
- **No-patch alternative** Keep the 32-row, K32 path or wait for upstream tuning.
- **Validation** The normal and GPU-profile native recorders exercise cache, alignment, resource limits and encoder dispatch. The E48 single-binding software WebGPU fixture included packed nibbles with half-float infinity and NaN bit patterns next to finite scales. Its outputs matched the CPU reference bitwise and isolated GPU time was 24–28% shorter in mirrored runs. The E128 single-binding case was checked at native selection with a device limit that admits its 285,474,816-byte weight tensor. Physical-adapter throughput and model first-token latency require separate measurements.
- **Removal** Remove this stage and its tests when upstream provides equivalent indexed loads with comparable precision and device performance.

## Live activation columns for grouped indexed prefill

- **Patch:** `ggml-webgpu-indexed-live-activation-columns.patch`, against llama.cpp `c212d25`.
- **Scope:** Stage only the columns consumed by the active invocations in a grouped indexed matrix workgroup, with zero padding through the last column tile. Compute input and destination row offsets once from each gathered slot.
- **Contract:** Reuse the existing metadata, two shared arrays, and the original layout of the output and staged activations. Preserve the ascending K accumulation order, dispatch geometry, precision, skipped-slot handling, and the shared memory capacity. The same grouped shader serves direct and indirect dispatch.
- **Validation:** Compare grouped and sparse expert outputs against the previous implementation for representative routing layouts. Report paired software WebGPU timing separately from physical-adapter and full-model behavior.
- **Removal:** Retire this shader change when upstream stages only consumed columns and avoids repeated offset calculation.

### Four-element activation loads

- **Patch** `ggml-webgpu-indexed-activation-vec4.patch`.
- **Scope** Use aligned F32 activation loads of four elements in complete
  K32 and K64 tiles, with 128 rows, for IQ4_NL and F32-accumulating NVFP4 prefill. Require the
  binding-relative activation offset and all active row strides to be divisible
  by 16 bytes. Other layouts use the scalar staging pipeline.
- **Contract** Preserve F16 activation staging, the K accumulation order,
  padding for unused routed columns, the same storage bindings and dispatch
  geometry. Complete weight tiles permit the guarded tail loads to be omitted.
  No extra storage allocation is required.
- **Validation and removal** Check normal and profile pipeline selection with
  aligned offsets, shifted offsets and padded strides. Compare emitted WGSL
  with the scalar path before extending the scope. Retire when upstream supplies
  equivalent staging.

## Paired-half Q8 prefill tiles

- **Patches:** `ggml-webgpu-q8-prefill-wide-m.patch` and `ggml-webgpu-q8-prefill-admission.patch`.
- **Scope:** Ordinary single-matrix Q8_0 x F32 to F32 with complete K blocks. Use the 64x32 tile for K>=5120 with at least 640 output workgroups, or at N=128 for K/M pairs 2304/1024, 2304/3072 and 3072/2304. Use the 32x32 tile at N128 for K/M pairs 10240/320 and 2304/384 to retain their original dispatch grids. Keep the overlap, subgroup-matrix, vector and base-geometry exclusions. Selection uses tensor shape and backend capabilities without model or device identifiers.
- **Additional shapes:** At N64 through N128, admit K/M 320/10240 and 640/2560 for the 64x32 tile and K/M 10240/320 and 2560/640 for the 32x32 tile. At N128, also admit K2560 with M6144, M10240 or M12288, K6144 with M2560 or M5120, and K5120 with M6144 for the 64x32 tile. New 64-row selections fall back to paired 32 rows with less than 6 KiB of workgroup storage. New paired selections require at least 4 KiB.
- **Contract:** Reuse the paired-half cache modes, labels, WG64/TK32 tiles and 16-word UBO. Decode signed packed Q8 bytes with the canonical 34-byte block layout and multiply the F32 scale before rounding the products to half. Store adjacent values as pairs and accumulate in the original K order. Preserve the existing bindings, offsets and global memory layout. No new buffers, exports, probe or host synchronization.
- **Validation:** Exercise actual factory dispatch and cache transitions in normal and profile providers. Check packed decoding, full output bits and guard regions in representative prefill shapes. At K3072/M2304/N128 the 64-row tile was faster than both 32-row candidates in mirrored software WebGPU comparisons. Physical-device prefill and ordinary first-token latency require model measurements.
- **Removal:** Delete the patch and its recipe entry when upstream supplies an equivalent Q8 prefill path with comparable numerical behavior and device performance.

## Wider paired-half Q2 prefill

- **Patch:** `ggml-webgpu-q2-prefill-wide-m.patch`.
- **Scope:** Ordinary contiguous Q2_0 x F32 to F32 GEMM with 33 to 128 input columns for K5120 and M6144, M10240, M12288 or M17408, and for K6144 or K17408 with M5120. Require default input and accumulator precision, singleton batch axes, 64 invocations and at least 6,144 bytes of workgroup storage. The device must support at least 1,088 workgroups on the X dimension. Single-column-tile, explicit precision, source overlap, vector and subgroup-matrix paths retain their existing selection.
- **Contract:** Reuse the 64x32 paired-half tile, K32, unchanged buffer bindings and 16-word uniform. Pack adjacent decoded half values into the existing shared-memory pairs. When N has a partial tile, select a cached variant that zero-fills the inactive columns without reading beyond the activation binding. Preserve the full-tile shader, all four Q2_0 codes, half rounding and F32 accumulation in ascending K order. Adapter checks apply to the paired selection alone.
- **Validation:** Cover ordinary and profiling provider selection, cache and limit fallbacks, and binding sizes that end after an 18-byte block. Replayed provider shaders agree with an independent arithmetic reference at full dispatch dimensions using sampled weight rows and a guarded fixture with all four codes. The 64-row tile won in both orders of mirrored software WebGPU comparisons for all four shape pairs. Physical-adapter performance and ordinary first-token latency remain unmeasured.
- **Removal:** Retire the patch, recipe entry and focused tests when upstream provides equivalent Q2_0 prefill behavior and device performance.

## Activation reuse across 128 dense Q2_0 rows

- **Patch** `ggml-webgpu-q2-prefill-m128.patch` against llama.cpp `7dca4a8daa`.
  Apply after the existing paired-half and partial-column GEMM patches.
- **Scope** K5120/M17408 and K17408/M5120 Q2_0 at N128 with the existing
  ordinary F32 paired-half selection. Require both X and total invocation
  limits of at least 128, plus 10,240 bytes of workgroup storage and the
  existing layout checks.
- **Contract** Stage each activation panel for 128 rows with a 16 × 8
  logical tile. Preserve K32, 32 columns, the eight-by-four outputs per
  invocation, and the existing F16 conversion and ascending F32
  accumulation. Dispatch 544 workgroups for K5120/M17408 and 160 for
  K17408/M5120, with the same bindings and uniform.
  Keep the 64-row shader where it remains eligible and use the ordinary
  fallback below its capacity requirements.
- **Alternative** Retain the previous 64-row paired-half tile.
- **Validation and removal** Check limits, layout, dispatch and cache reuse
  in both provider modes. Compare the full output and independent F64
  samples using the generated shaders. Software GPU timestamps compare the
  full grid in both vector width configurations. Remove when upstream
  provides equivalent reuse and correct dispatch for this layout.

## Four-value shared staging for dense Q2_0 projections

- **Patch** `ggml-webgpu-q2-qkv-shared-k4.patch` against llama.cpp
  `7dca4a8daa`. Apply after the dense Q2_0 selector and four-value
  paired-half staging for Q4. Apply `ggml-webgpu-q2-prefill-m128-shared-k4.patch`
  after this stage for the 128-row tiles and the K5120/M6144 gate projection.
- **Scope** The 64-row paired-half paths for Q2_0 K5120/M10240/N128 and
  K5120/M6144/N128,
  and the 128-row path for K5120/M17408/N128 and K17408/M5120/N128.
  Keep the existing device, precision, shape and binding checks.
- **Contract** Stage four F16 values per shared-memory element, preserving
  packed weights, F16 rounding, F32 accumulation in K order, the selected
  output tiles, shared allocation and 16-word uniform. Keep a distinct
  pipeline key. Other partial inputs and a fallback from 128-row to 64-row
  tiles use their original staging; the partial-column exception below is
  independently selected.
- **Validation and removal** Exercise the exact shape, adjacent shapes,
  offsets, capacity and cache reuse in both provider modes. Verify all
  output bits and independent decoded samples on the full replay. Remove
  the patch when upstream provides equivalent staging.

## Four-value shared staging for a partial Q2_0 projection

- **Patch** `ggml-webgpu-q2-prefill-partial-k4.patch` against llama.cpp `b12973`.
  Apply after the existing Q2_0 K4 selectors and paired-half shader overlays.
- **Scope** The ordinary Q2_0 K5120/M17408/N90 paired-half path with F32
  activations and output. Keep the existing precision, layout, input-binding
  overlap, singleton batch and device checks. Neighboring column counts retain K2.
- **Contract** Reuse the existing four-value loader and ascending F32
  accumulation. The loader checks the column before reading activation
  storage and writes positive zero for inactive columns. Preserve all four
  quantized codes, F16 rounding, the 64-row tile, 6,144 shared bytes, 816
  workgroups, storage bindings and the sixteen-word uniform. Cache the
  partial K4 variant separately from K2 and full-column K4.
- **Validation** Compare normal and profiling provider selection, offsets,
  limits, precision, cache reuse and neighboring shapes. Full-size software
  WebGPU replay with sampled model rows checks all output bits, decoded F64
  samples, inactive columns and unchanged inputs. Mirrored timing with a
  warmed control improves this isolated kernel; physical-adapter and
  model-wide first-token latency remain unmeasured.
- **Alternative and removal** Retain the existing K2 partial-column shader.
  Remove this overlay when upstream supplies equivalent bounded staging
  and measured performance for the same layouts.

## Four-value shared staging for dense Q4_K prefill

- **Patch** `ggml-webgpu-q4-prefill-shared-k4.patch` against llama.cpp
  `7dca4a8daa`. Apply after the paired-half templates and dense tile selectors.
- **Scope** The existing Q4_K paired-half m8 tile for K6656/M19968 and at
  least 32 input columns, with unbatched F32 activations and outputs. Require
  64 invocations and 6,144 bytes of workgroup storage. The previous shape
  and overlap checks still apply.
- **Contract** Read and write four F16 staging values together. Keep the
  ascending F32 accumulation, F16 conversion, tail zeroing, bindings,
  uniform, grid and total shared memory. Distinguish the new shader in the
  cache and profiling label.
- **Alternative** Keep the existing two-value shared staging.
- **Validation and removal** Check cache and shape boundaries in both
  provider modes. Match generated shaders to numerical replay, including
  complete and partial column tiles, nonzero offsets and guard values.
  Compare full grids using software GPU timestamps. Remove when upstream
  stages equivalent four-value tiles with the same arithmetic.

## Short cooperative Q4_0 matvecs

- **Patches:** `ggml-webgpu-q4-zero-short-workgroup.patch` and `ggml-webgpu-q4-zero-single-block.patch`.
- **Scope:** Ordinary single-column Q4_0 × F32 to F32 matvecs with complete blocks, K up to 1024 and at least 1024 output rows. Require checked batch broadcasting, supported subgroup limits and enough device invocations for the selected size. Preserve the existing independent-subgroup priority. Indexed, integer-dot, overlapping and epilogue paths retain their existing selection.
- **Contract:** Each block is processed by four lanes. Size the workgroup for every useful lane and at least one full subgroup. Each of those lanes can then visit its block once without a loop. The existing pipeline key distinguishes the specialization from the generic shader at the same width. Preserve four output rows per workgroup, the dispatch grid, the scale and accumulation order, and all bindings. At K256 with subgroup width up to 32, this uses 32 instead of 256 invocations and 512 instead of 4096 bytes of workgroup storage.
- **Validation:** The normal and profiled native provider tests cover actual selection, cache identity, four-row tiling, a partial final row group, host dispatch and fallback conditions. The ordinary WebGPU Wasm64 provider compiles with both patches. Generated WGSL produced bit-identical results in paired software WebGPU runs at reported subgroup widths 16 and 32 for K256/M1536, M1537 and M2560, and K512 and K1024/M1536. The short shapes took less GPU time in those runs. Device-level and full-model measurements remain outstanding.
- **Removal:** Remove the stage and focused coverage when upstream chooses equivalent geometry for short Q4_0 operations.

## Four-value shared staging for Q4_0 prefill

- **Patch** `ggml-webgpu-q4-zero-prefill-shared-k4.patch` against llama.cpp
  `7dca4a8daa`. Apply after `ggml-webgpu-q4-prefill-shared-k4.patch`.
- **Scope** Add Q4_K K5120/M17408/N128 to the existing paired-half m8 K4
  selection. For Q4_0, the tuned shapes are K2560/M10240/N128,
  K10240/M2560/N128, K6144/M1536/N128, K7680/M2048/N128, and K2048/M512 with N112 or N128.
  Require the listed weight type, singleton batch axes, and F32 input and
  output. The tile still requires 64 workgroup
  invocations, 6,144 bytes of shared storage, and the existing layout,
  precision and overlap checks.
- **Contract** Decode the low and high nibbles of each packed word into
  separate groups of four half values. Preserve the F16 conversion,
  ascending F32 accumulation, shared storage size, bindings, uniform and
  grid. The cache distinguishes this route from pair staging and Q4_K.
- **Validation and removal** Check the native selector, dispatch and cache
  and replay the emitted shaders over the full grid. On Apple WebGPU, the
  K7680/M2048 down projection with real LFM3 Q4_0 weights matched every output
  bit and ran 1.44× as fast in both comparison orders. The K2048/M512 K/V
  projections also matched every output bit and ran 1.33× as fast. With the
  Qwen 27B Q4_K gate and up weights, every output bit matched and that shape
  ran 1.18–1.22× as fast. End-to-end
  model timing remains unmeasured. Remove when upstream supplies equivalent
  Q4_0 staging. The unpatched recipe keeps the two-value shared staging.

## Ordinary fixed-subgroup Q4 matvecs

- **Patch:** `ggml-webgpu-q4-subgroup-matvec.patch`.
- **Scope:** Only ordinary Q4_0/Q4_K x F32 to F32 matvecs with N1 and complete blocks are eligible. Admit K1024..4096 and M>=4096 with checked broadcast/u32 bounds. For singleton weight/input/output batches, admit 4096<K<=17408 and M>=2560, plus Q4_K at K7680..10752 and M=2048. M=2048 fills complete row groups at both supported subgroup widths. The additional shape rule depends on tensor dimensions and dtype. Actual strides and physical binding ranges remain caller contracts. Exclude indexed inputs, MMVQ, source overlap and epilogues. Subgroup width follows the existing fixed advertised S16/S32 and optional requested S16 policy above.
- **Contract:** reuse the existing independent-subgroup main and unchanged canonical accumulator/declarations. Each subgroup owns four rows in WG128; partial active subgroups retain the existing virtual-lane completion and non-owner collective participation. Existing subgroup-size/type keys and shader decisions define cache identity and output grid. Do not change Q8 selection, other dtypes, bindings, sixteen uniform words or host buffer-allocation/queue implementation. Pipeline cache variants and cold compilation still follow the existing ownership rules. Partitioning blocks among lanes changes floating-point addition/reduction order, so cross-path bit equality is not required.
- **Integration:** append a checked normal/profile header-only stage after wide-M prefill selection. Keep shape/range eligibility separate from the fixed-width policy, record actual compiled copies. Reuse the existing embedding without new shader files, profiles or public ABI.
- **No-patch alternative:** retain cooperative workgroup reduction or wait for equivalent upstream tuning. Upstream settings do not expose this per-type subgroup mapping.
- **Validation and limits:** source/native factory/cache/geometry and rejection checks cover the guarded selector. Finite authored numerical comparisons use the original-F32 dot bound and check guards and inputs. Software hot-buffer comparisons at M=2048 cover both K endpoints and fixed S16/S32. Intermediate K, requested-width device timing, cold compilation and model throughput remain unmeasured by those comparisons.
- **Removal:** remove the stage and associated build/provenance/tests when upstream supplies equivalent selection or the owner withdraws it. Re-review block lane stride, partial subgroup completion, shape arithmetic, factory keys and host grid coupling on updates.


## Independent subgroups for compact Q4 output projections

- **Patch** `ggml-webgpu-q4-compact-output-matvec.patch` against llama.cpp
  `7dca4a8daa`. Apply after the ordinary Q4 subgroup and width-control patches
  in both normal and profile modes. The existing selection thresholds exclude
  these shapes, and the runtime has no shape-level selector setting. The
  unpatched recipe keeps the cooperative shader.
- **Scope** Admit Q4_0 at K2048 or K4096 with M1536 and at K2048 or K7680 with
  M2048. Admit Q4_K at K2048 with M2048. Each addition requires a single column
  and singleton batch axes in all three tensors. The existing F32, layout,
  device capability and ordinary matvec checks still apply.
- **Contract** Reuse the 128-invocation kernel, with four output rows per
  independent subgroup. Keep the existing fixed and requested subgroup width
  policy, canonical fallback, pipeline keys, bindings and uniforms. No new
  buffers are needed. Reduction order can differ from the cooperative kernel.
- **Validation and removal** Compare the emitted shaders with independent
  references in mirrored software WebGPU runs at subgroup widths 16 and 32.
  Exercise dispatch and optional-pipeline fallback with the native provider.
  Physical GPU throughput and model timing need separate measurements.
  Remove this stage when upstream admits these projections with equivalent
  numerical behavior and device performance.

## Independent subgroups for the Q4_0 512-row projection

- **Patch** `ggml-webgpu-q4-zero-512-subgroup.patch` against llama.cpp
  `7dca4a8daa`, after the existing Q4 selector and requested-width stages.
- **Scope** Reuse the existing independent Q4_0 matvec for K2048/M512,
  N1 and singleton batch, for fixed subgroup width 16 or 32 and for an explicit
  requested width 16 when subgroup-size-control is enabled. The additional
  `ggml-webgpu-q4-zero-512-requested.patch` applies after the fixed-width stage.
  Other variable-width configurations keep the cooperative path. Existing
  ordinary matvec, layout, alias and resource checks apply.
- **Validation and removal** Verify selector and encoded parameters in normal
  and profile providers and compare actual emitted WGSL on a device with an
  independent reference. Physical-device and full-model performance are not
  established by software replay. Remove when upstream offers equivalent
  selection and validated device behavior.

## Shared indexed IQ3_S prefill and SwiGLU

- **Patch** `ggml-webgpu-iq3s-prefill.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Adjacent IQ3_S gate and up projections with K2560/M640, 512
  experts per bank and ten routes, followed by split SwiGLU.
  An available bundle handles 39 to 128 input tokens.
  Each bank needs a single storage binding and the alignment used by the
  ordinary M128 indexed kernel. The projections share a packed F32 input and
  the same expert IDs. Honor extra
  readers, tensor visibility, storage overlap and device limits.
- **Execution** Gather once and partition the route tiles by live column count
  on the GPU. Dispatch the two consumers indirectly on the same queue.
  The short kernel handles one or two columns without shared staging. The dense
  kernel shares X staging across projections. Both write the final SwiGLU
  output. Routing uses about 18 KiB of reusable scratch at 256-byte alignment
  and a 24-byte indirect argument buffer per eligible backend context.
  Create the bundle after the first eligible ordinary 128-token batch has
  been queued. Smaller batches use the ordinary sequence until the bundle
  is ready. Wasm issues the three pipeline compilations asynchronously after
  the first submit. A later graph adopts the bundle once all three pipelines
  and three error scopes have completed successfully. Callbacks own their
  completion records so they can return handles after context destruction.
  Native WebGPU keeps synchronous pipeline creation. Routing capacity is the
  same across sizes.
- **Validation and removal** Check prepared normal and profile sources, native
  graph admission and dispatch, interleaved completions, rejection and context
  destruction, scratch reuse across batch sizes, and emitted
  shader outputs against the ordinary sequence for mixed, short-only and
  masked routing. Measure model prefill
  on physical devices before attributing a model-wide speedup. Remove when
  equivalent upstream graph and routing support is available.

## Shared indexed IQ3_XXS prefill and SwiGLU

- **Patches** The shader bodies in `ggml-webgpu-iq3s-prefill.patch` and
  `ggml-webgpu-iq3xxs-prefill-host.patch` against llama.cpp `ee4671584c`.
- **Scope** For 90–128 input tokens, fuse adjacent IQ3_XXS gate and up
  projections at K2560/M640 with 512 experts and ten routes, followed by
  split SwiGLU. Both weight banks must fit separate storage bindings.
- **Contract** Use the 98-byte IQ3_XXS decoder with the existing shared
  routing and projection bodies. Preserve F16 staging and accumulation
  order and write the F32 SwiGLU result directly. Keep each format's
  pipeline readiness, fallback, routing storage and profile labels
  independent. Only a full 128-token graph starts preparation after the
  ordinary submission. Smaller graphs reuse a ready bundle. No model
  weights are duplicated.
- **Validation and removal** Check cold, pending, ready and rejected
  attempts for both formats, incompatible shapes and mixed weight types,
  and physical binding limits. Compare shader outputs and indirect
  dispatch with the ordinary sequence for dense and mixed routes. Remove
  when upstream supplies equivalent checked prefill fusion.

## Aligned shared byte-to-word loaders

- **Patches:** `ggml-webgpu-aligned-word-load.patch` and `ggml-webgpu-aligned-word-load-integration.patch`. The integration file records the existing canonical include redirection for the corrected generated shader header.
- **Scope:** in `load_u32_at_src` and `load_u32_at_src0`, select the containing word for both reads at a four-byte-aligned offset and the following word for the hi read otherwise. A masked left shift returns lo|lo at alignment without a control-flow branch. The previous eager following-word read is unnecessary and reaches the binding end for a complete Q4_0 final word with a minimal binding. No observed GPU failure is claimed.
- **Contract:** keep the nonaligned two-word join, all other declarations, arithmetic, selectors, bindings, grids and ABI bytes. This correction does not establish all-dtype bounds safety or repair a nonaligned call without a complete four-byte span, including separate partial-field overreads. It adds no runtime allocation, conversion, callback or probe.
- **Integration:** preserve the upstream checkout. Apply the accepted helper patch to a private WGSL template **before** invoking the upstream embedding generator. Its canonical header explicitly replaces the original canonical include through the integration patch; never include both symbol sets in one translation unit. The generator owns raw-string chunks and reserve capacities, not a historical header digest. The five dedicated embeddings use their own original shader inputs plus this same corrected WGSL template, followed by the unchanged upstream generator. No C++ string-body extraction or replacement applies this correction. The optional-Q8 annotations are likewise expressed in the explicit WGSL patch listed above. Record observed template/generator inputs and the final compiled copies as provenance, not proof of behavior.
- **No-patch alternative:** retain the accepted early-return correction or wait for the equivalent upstream correction. Supported runtime settings do not change these helper statements.
- **Validation and limits:** compile all canonical shader constants and compare their decoded strings against the original shaders with only the two accepted helper changes. A small-chunk generator fixture checks functions spanning C++ string boundaries. Dedicated C++ consumers compare the decoded shader strings, including the optional-Q8 form, against the recorded numerical fixture; bounded scalar byte oracles cover all four offset residues, complete nonaligned spans and minimal aligned bindings. Source range traces cover the Q4_0 final word and GET_ROWS consumer. Native translation-unit/include tests and finite GPU checks remain distinct from full runtime, model-quality, performance and target-device validation.
- **Removal:** remove this patch, final preparation stage, renamed embedding and associated build/provenance/tests when upstream supplies the same behavior or the owner drops it. Re-review all generated consumers, chunk ownership and actual include composition at each upstream update.

## Bounded WebGPU host checkpoint readback

- **Patch:** `ggml-webgpu-checkpoint-batch-readback.patch`.
- **Accepted scope:** the owner's inference-performance work permits batching
  existing host checkpoint reads while preserving the host snapshot format,
  synchronization, caller ownership and normal large-read memory policy.
- **Integration:** every browser WebGPU profile prepares one checked context TU
  and the WebGPU provider plus a shared versioned registry-contract header.
  CMake replaces the context only under Emscripten and preserves its original
  quoted-header lookup on that one source. CPU-only and native context sources,
  ON_DEVICE and file writers, public ABI/schema, shaders and model graphs stay
  upstream. Pristine vendor source is never changed.
- **Contract:** group only consecutive small requests on the same device, at
  most 256 entries and 4 MiB of staging per batch. A request is never split.
  Single requests and large requests keep the scalar getter. The optional
  callback may decline only before enqueue, map or destination write; failures
  after work begins are terminal. Request order, including destination aliases,
  is preserved. An explicit one-shot flush is inside existing state API error
  handling; destructors do no readback or retry. Caller memory remains owned
  until the blocking call returns.
- **Coupling:** pinned context writer/callers, tensor/view buffer conventions,
  registry and WebGPU staging/map helpers. Normal/profile composition, shared
  headers, patch, source contracts and final copies are recorded. Reassess these
  boundaries when upstream changes rather than widening a hash allowlist.
- **Evidence and limits:** CPU packing/writer controls and a tiny authored model
  on normal Wasm64 verify exact checkpoint/restore/logit/token results, fewer
  maps for multi-read snapshots, unchanged single-read behavior and bounded
  destination lifetime on a copy failure. These do not establish browser,
  real-model performance, app cancellation, device-loss recovery or large-model
  memory peaks. No target-device speedup is claimed.
- **No-patch alternative:** keep upstream's per-tensor blocking getters or wait
  for a corresponding upstream batched state writer/backend contract.
- **Removal:** equivalent upstream support or withdrawal of this optimization;
  retire the checkpoint entry, context source replacement, preparation and
  checkpoint tests together. Preserve the shared batch provider while
  scheduler readback uses it.

## Ordered WebGPU readback for CPU split inputs

- **Patch** `ggml-webgpu-split-batch-readback.patch`, after the shared
  checkpoint readback provider.
- **Scope** Read one or more consecutive computed inputs from one WebGPU
  queue to a CPU split using one copy slot. Require matching tensor
  layouts and valid host destination ranges. Fit the aligned transfers
  within the existing 4 MiB staging bound. A single input can skip the
  separate source queue completion wait before its copy and map.
- **Contract** Synchronize the CPU destination once. Check that each source
  belongs to the scheduled backend's actual device and queue, then perform
  the ordered copies and one blocking map. Preserve user inputs, prefetch,
  host-weight callbacks, and parallel copy paths. An unsupported run uses
  the existing scalar copies in order. An operational failure after a
  submit follows the existing fatal error path.
- **Verification and removal** Check byte parity, queue and map counts,
  fallback, source ownership and reuse with the actual native scheduler and
  WebGPU encoder. Validate actual model latency separately. Remove this
  stage when the upstream scheduler supplies equivalent ordered readback.

## Defer blocking prefetch for one CPU split readback

- **Patch** `ggml-webgpu-defer-split-readback.patch`, after ordered CPU
  split readback. A WebGPU backend can offer a side-effect-free check for
  the same source ownership, physical ranges, copy usage and destination
  as its blocking readback.
- **Scope** Defer prefetch only when all inputs of the next single-copy CPU
  split form one eligible run from this queue. Require both an earlier
  result and a result the current GPU split will write. The CPU already
  depends on that submission. The allocation graph keeps the sources live
  through the readback. Evaluation callbacks and pending host-weight copy
  callbacks keep their existing ordering.
- **Fallback** An absent or rejecting check leaves prefetch and the
  later readback unchanged. The readback still validates at execution and
  retains the existing failure semantics. No extra staging allocation is
  needed to defer the copy.
- **Verification and removal** The native provider fixture checks the mixed
  run, a rejected check, source ownership, payloads, a copy callback that
  updates the earlier source, and scheduler reuse. The CPU profile includes
  successful mapped transfers in `get_tensor`, including those from a single
  split input. Remove this stage when upstream supplies equivalent same-queue
  readback scheduling.


## Ordinary Q6 independent and requested subgroup matvecs

- **Patch:** `ggml-webgpu-q6-subgroup-matvec.patch`.
- **Scope:** ordinary Q6_K x F32 to F32 matvecs with N1, complete K256 blocks, K1536..10752 and M>=2048. Preserve tensor-shape, broadcast and u32 checks; exclude indexed inputs, MMVQ, overlap and epilogues. No model, vendor or OS branch is added. Physical strides and binding capacity remain existing caller/device contracts.
- **Contract:** reuse the unchanged Q6 accumulator/210-byte signed-scale decoder and existing full/partial independent main at WG128 with four rows per subgroup. Fixed advertised S16/S32 share pure eligibility with requested S16 through the existing real-feature/range policy. Resolve the existing dtype/mode/requested-width key before lookup. Rejected optional keys rebuild complete canonical decisions from the current context, retaining the existing short-K WG128 and longer-K WG256 fallback; no silent recovery from terminal/device-lost failures is added.
- **Integration:** append a checked normal/profile header-only stage after subgroup-size control. Preserve all CPP, generated shader embeddings, optional SDK helper, ABI, sixteen uniform words, host grid, allocation and queue bytes. Report the actual final compiled composition, not an intermediate prefix.
- **No-patch alternative:** retain cooperative reduction or await equivalent upstream selection.
- **Validation and limits:** finite authored numerical bounds, source/factory/cache/grid and physical-range checks are separate gates. Floating-point partition and reduction may differ, so cross-path bit identity is diagnostic. Direct software hot evidence covers a down projection, two bounded heads and one larger resident test, not full vocabulary, all intermediate shapes, actual model quality or Windows/macOS speed. No new preload, dequantization copy, probe, clock or GPU wait is introduced.
- **Removal:** retire this stage and its build/provenance/tests when upstream supplies equivalent selection or the owner drops it. Re-review lane stride, partial-subgroup ownership, shape/u32 checks, typed keys, current-context fallback and device feature/limit contracts on updates.

## Long-K fixed-subgroup Q4_K and Q6_K matvecs

- **Patch:** `ggml-webgpu-long-k-matvec.patch`.
- **Scope:** Extend the existing independent Q4_K and Q6_K ordinary matvec paths to the complete K19968/M6656/N1 shape with F32 input and output, singleton batches and an advertised fixed subgroup width of 32. Keep the existing bounds for fixed SG16 and requested subgroup widths. The original layout, overlap, epilogue, indexed and MMVQ exclusions also apply.
- **Contract:** Reuse each type's independent shader and bindings. The scalar
  SG32 kernel produces 16 rows per 128-lane workgroup and dispatches 416
  workgroups. The aligned packet overlays can instead select 32 rows and
  208 workgroups. The reduction order can differ from the cooperative kernel.
- **Validation:** Exercise selection, dispatch, cache reuse and the existing fallback boundaries in both provider modes. Local software WebGPU replay checks output bounds and paired timing using complete rows sampled from the corresponding packed weights. Physical GPU generation speed requires model measurements.
- **Removal:** Drop the stage when upstream selects a comparably fast implementation with equivalent numerical and layout behavior.

## Dense Q2_0 independent subgroup matvecs

- **Patch:** `ggml-webgpu-q2-dense-subgroup-matvec.patch`, against llama.cpp `c212d25`.
- **Scope:** Use fixed subgroups of 16 or 32 lanes for contiguous single-batch Q2_0 × F32 → F32 matvecs with one input column. Use these K/M pairs: K=5120 with M=6144, 10240, 12288, 17408, or 248320, and M=5120 with K=6144 or 17408. Require 128 workgroup invocations and exclude merged source bindings, indexed operations, epilogues, and MMVQ.
- **Contract:** Reuse the existing independent subgroup shader and its handling of partial subgroups. The Q2_0 accumulator, sixteen uniform words, and original packed storage layout stay the same. Reduction order can differ. The provider derives the smaller grid from the existing pipeline decisions.
- **Validation:** Native provider tests exercise dispatch, cache reuse, and fallback in both provider modes. Isolated software WebGPU replay checks all outputs and output bounds with sampled real rows at the full dispatch dimensions, including a control with all four codes and a shifted binding start. Full-model generation and physical GPU speed require separate measurement.
- **Removal:** Drop the stage when upstream provides equivalent Q2_0 matvec selection and layout coverage.

## Dense Q2_0 vocabulary binding windows

- **Patch:** `ggml-webgpu-dense-q2-row-windows.patch`, against llama.cpp `7dca4a8daa`.
- **Scope:** Split the contiguous 5120 × 248320 projection into aligned weight
  row and output column ranges on devices that can allocate the tensors but
  cannot bind them in full. The weight must already reside on the same WebGPU
  device. Automatic model placement and oversized CPU weight transfers are
  outside this path.
- **Contract:** Reuse the existing matvec shaders for one to four columns.
  Larger operations use the register-tiled matrix shader with a logical
  output column stride. Binding windows address the existing buffers. Check
  physical spans, precision, scaling, and dispatch limits before encoding.
  A preallocated leaf can be scheduled even when it exceeds one
  binding. Zero-column operations are no-ops for resident weights, so an
  intermediate prefill need not transfer the vocabulary weight. Reserve
  enough parameter slots for the largest accepted operation at a batch edge.
- **Validation:** Native coverage checks shape, placement, binding ranges and
  command counts at the device limit. Software WebGPU replay checks numeric
  output from emitted shaders. Remove when upstream supports equivalent
  resident dense projections with storage binding windows.

## Bounded placement of dense vocabulary weights

- **Patches:** `llama-model-bounded-output.patch` and
  `ggml-webgpu-bounded-q2-storage.patch`, against llama.cpp `7dca4a8daa`.
- **Scope:** The additional loader takes the caller's physical output-column
  limit. A separate, contiguous 5120 × 248320 Q2_0 output weight of a Qwen35
  decoder can use checked optional WebGPU allocation if ordinary placement
  declines it. Tied weights, scales, tensor overrides and MTP loads use
  ordinary placement. The existing loader remains available for callers
  using arbitrary graph shapes or intentionally retaining the weight on CPU.
- **Contract:** The device checks physical size, dispatch budgets for both
  vector and tiled paths, and room for the complete logits binding after
  padding and alignment. Context setup and execution check the promised
  bound. Weight allocation exhaustion reopens the same files with ordinary
  placement. The existing context retry ABI also covers the promoted weight.
  `llama_model_get_output_column_placement` reads the disposition of the
  original positive-width load and the effective limit of the final model.
  An optional allocation retry keeps the first attempt's width evaluation
  while the fallback model reports an effective limit of zero. A separate
  explicit recovery load has no width request of its own. Hosts can reuse a
  model across positive bounds when the loader reports that it did not use
  the requested width for a device placement probe.
- **Activation selection** At llama.cpp `43f93ee8f`, the BF16 probe builds a
  graph before checking backend support. The Qwen35 head can still read BF16
  after `build_out_f32()` changes its result to F32. The bounded output check
  would reject that graph before the probe could fall back. With a nonzero
  effective limit, `resolve_act_type()` selects F32 before building the probe.
  Ordinary placement keeps upstream selection. Callers can also request F32
  explicitly. Remove this condition when the projection accepts BF16 input
  or upstream can handle this graph rejection during activation selection.
- **Dependencies:** Dense Q2_0 row windows and the checked optional storage
  allocator. Remove the loader and device probe when upstream can place the
  same oversized weight safely using the actual graph limits.
- **Validation:** The native device fixture exercises the allocation probe
  with a metadata-only weight and two binding limits, and checks rejection of
  BF16 input with F32 logits. The CPU `weight-plan` fixture simulates effective
  and ordinary placement on a synthetic Qwen35 model and checks activation
  selection during context initialization. ABI tests validate the
  pointer arguments, output limit and suspending export. End-to-end throughput
  and memory usage depend on the GPU and require real-model measurement.

## Empty media markers in chat templates

At llama.cpp `79513e8fbb9d1d668b5d5f085789576aa077b061`, both the Jinja and
legacy renderers collect media markers from message parts. An empty marker
matches at every position and leaves the splitter at the same byte.
`common-chat-empty-media-marker.patch` skips empty strings only when collecting
delimiters in `common/chat.cpp`. Message content, whitespace and the marks on
nonempty media stay under upstream control.

Callers could omit empty media parts before rendering. That would change how
the renderer joins adjacent text and require every caller to handle this case.
The patch is independent of vocabulary initialization. The `chat-native` test
checks empty text and mixed empty and nonempty markers with both renderers.
It exercises native template application without Wasm marshalling. Remove
this patch when upstream handles empty markers in both paths.

## Independently owned model vocabulary and chat metadata

- **Scope:** reuse native vocabulary and chat metadata for a host-owned graph.
  This leaf boundary does not extend to llama.cpp model, memory or execution
  internals; expanding the upstream patch scope requires explicit approval.
- **Patch:** `common-chat-independent-vocabulary.patch`. Extract the existing chat
  initialization body into a vocabulary/metadata entry point; keep the native
  model entry point and its default/tool/task template, BOS/EOS and add-token
  semantics. The native generation loop, graph builders and kernels are untouched.
- **Leaf bindings:** `native/model-graph/model-graph.cpp` uses the existing metadata-only model
  loader and vocabulary implementation without constructing a dummy model. It
  also queries actual architecture recognition and supplies reusable candidates
  to existing CPU samplers for external logits. No external code, native function
  pointer, model-specific builder or model-file I/O policy is introduced.
- **Coupling:** private loader/vocabulary/architecture interfaces require review;
  the extension ABI is fingerprinted. The changed chat translation unit is prepared in an isolated build
  overlay, with checked inputs, patch and outputs; upstream remains pristine.
- **No-patch alternative:** require existing native architectures or separately
  implement tokenization/prompt handling. That does not satisfy the approved
  unknown-architecture reuse goal.
- **Validation limits:** compilation and authored boundary tests are not a claim
  of browser inference, real model equivalence or unchanged native throughput.
- **Removal:** retire the overlay and adapters when upstream exposes independent
  vocabulary/chat initialization, or when the model-graph extension is removed. Review API, ownership and semantic changes before expanding that boundary.

## Representable WebGPU allocation limit

- **Patch:** `ggml-webgpu-buffer-size-limit.patch`.
- **Accepted scope:** preserve upstream's `maxBufferSize` allocation limit while
  preventing its uint64-to-size_t conversion from wrapping on 32-bit hosts.
  Clamp the uint64 value to the graph allocator's existing `SIZE_MAX / 2` chunk
  limit before narrowing, only when size_t is narrower than uint64_t. A 64-bit
  host returns the full reported value, including the uint64 maximum.
- **Integration:** one checked final stage in the shared WebGPU build-tree source
  for existing normal and diagnostic profiles. Storage binding limits, upstream
  chunked memset, queue ordering, allocator and public ABI are unchanged.
- **Coupling:** the private buffer-type getter, device limit field and graph
  allocator width contract, pinned separately from tensor-copy exceptions.
- **No-patch alternative:** keep upstream conversion, which returns zero for a
  reported 4 GiB allocation limit on a 32-bit host, or defer this upstream pin.
- **Validation and limits:** source-bound getter checks at actual 32/64-bit widths
  use controlled limits without allocating huge buffers. They do not establish
  which adapters report such limits or browser behavior at those sizes.
- **Removal:** upstream preserves the representable allocation limit before
  narrowing, or supported profiles no longer include 32-bit WebGPU hosts. Remove
  this patch, preparation, provenance and independent tests together.

## Scalar Flash Attention masking and KV tiles

- **Patches** `ggml-webgpu-flash-attn-maskskip.patch` and
  `ggml-webgpu-flash-attn-wide-scalar-kv.patch` apply to llama.cpp `43f93ee8f`.
- **Mask scope:** scalar prefill with F32 Q, F16 K/V in separate bindings, at
  least 32 queries and 768 keys, and an F16 mask with contiguous key rows and
  zero ALiBi max bias. Before loading K and V, skip a tile only when every
  in-bounds score for every active query has the F16 negative infinity mask.
  A partial subgroup conservatively retains the tile. Other variants retain
  their existing mask behavior.
- **Tile scope:** the same scalar prefill types and length bounds, with or
  without a mask, equal Q/K and V head dimensions of 128, 256 or 512, and at
  least 32 KiB of workgroup storage. Calculate the KV tile width using the
  shader's shared K/V staging, query and probability arrays and any mask votes,
  rounding each allocation for WebGPU validation.
  Cache the actual geometry before creating a pipeline. Different tile widths
  can change floating-point rounding in probability and output accumulation.
- **Apple D256** retains width 23 when upstream selects 24 for a scalar
  workgroup of 128 with four query rows, fixed subgroups of 32 and exactly
  32 KiB of shared storage. This requires one batch, token-major F32 Q and
  separate token-major F16 K/V with two KV heads, one contiguous F16 mask
  shared across heads, scale 1/16 and no sinks, bias, row indices, softcap,
  matrix support or masked-tile skipping. For 256 or 512 keys, the measured
  query counts are 31, 32, 64, 127 and 128 for 24 heads, and 127 and 128 for
  16 heads. At 768 keys only 24 heads and 31 queries qualify. All other
  shapes continue through the existing tile selection.
- **Integration:** both patches apply to normal and profiling source
  preparations. The aligned-word shader family embeds the patched scalar tile
  through the upstream generator. The source receipt records the patch and
  shader input identities. The width patch follows the mask patch to account
  for its shared votes. Flash Attention preparation passes the Apple vendor
  identifier through the shader context for candidate inputs. The pipeline
  cache uses the selected tile width. There is no public ABI or binding layout
  change.
- **Validation and limits:** native provider cases check admission, cache and
  shader specialization. Software WebGPU comparisons cover causal and sliding
  windows, head-specific masks, sinks, tails, and nonzero binding offsets.
  Exact skipping preserves the tested finite outputs at the same geometry and
  follows CPU mask semantics for nonfinite K/V in wholly masked tiles. Mixed
  tiles retain the existing shader arithmetic. Wider-tile comparisons use
  numerical tolerances. On one Apple GPU, width 23 reduced kernel time by
  3.9–15.9% against width 24 for the 15 shapes above with synthetic causal
  masks. Both widths passed the numerical checks. The selector checks mask
  layout and does not inspect mask contents. These timings do not establish
  model-level performance or results on other devices.
- **No-patch alternative:** retain the upstream scalar kernel and tile sizing,
  or adopt corresponding upstream support when available.
- **Removal:** retire each patch when upstream provides equivalent behavior or
  its scope is withdrawn. Recheck the per-tile reduction, mask indexing and
  workgroup storage budget when either upstream shader or factory changes.
  Remove the Apple override independently when upstream selects an equivalent
  width or repeat measurements no longer support it.

## Depth residual mixing

The [Inkling graph](#packed-row-views-in-the-inkling-graph) exposes a blend
only when the transpose can be consumed once. Both blends read the normalized
F32 states directly, share F32 probabilities and accumulate in depth order.
The upstream small-K matrix path also preserves F32 inputs at this pin.

- **Staged blend** `ggml-webgpu-depth-blend-staged.patch` fuses an adjacent
  transpose copy and its sole matrix consumer. The original stack and
  softmax remain available to other readers. The matcher accepts F32 width
  2304, depth 2–5, 1, 3 or 4 queries, and 1–128 tokens with default matrix
  precision. A 128-lane workgroup owns 128 columns and shares at most 80
  bytes of probabilities. The Y dimension selects independent token slices.
  For a single token whose result is exactly one depth row, each lane
  overwrites its own column using the input binding. Other overlaps may
  use the dead CONT allocation as disjoint scratch and copy back in a
  second dispatch when the result and both dispatches fit.
- **Single dispatch** `ggml-webgpu-depth-score-blend.patch` also fuses the
  score and softmax for a closed graph with one query, one token, width
  2304 and depth 2–4. Depths 2 and 4 require disjoint input and output
  bindings. Depth 3 requires the output to coincide with the first state
  row. Each lane rereads the same four-element vectors it used for scoring
  before writing its own vectors. The 256-lane workgroup uses the existing
  score/softmax budget of 4,160 bytes for reduction, scores and probabilities.
- **Closure and validation** Check readers and raw views across scheduler
  slices after cold pipeline creation. Shared or observed copies, unsupported
  overlaps, subgroup matrix support, insufficient device limits and pipeline
  rejection retain the applicable fallback dispatches. Exercise late readers,
  exact and shifted row aliases, and workgroup limits through both providers.
  Compare the emitted variants with the ordinary F32 graph at actual buffer
  offsets, including cancellation and guard ranges. Remove these overlays
  when upstream avoids the transpose with equivalent precision and dispatch
  behavior.

- **Patches:** `ggml-webgpu-depth-mix.patch` and
  `ggml-webgpu-depth-mix-view-sources.patch` against llama.cpp `c212d25`.
  Both builds share the view index through the graph encoder installed by
  `ggml-webgpu-relative-bias-host-normal.patch` on `79513e8f`.
- **Scope:** contiguous F32 states of width 2304 and depth 2 to 5, with 1, 3 or
  4 learned queries. Match the complete sequence from depth concatenation to
  RMS normalization, query scores, unmasked softmax and weighted output.
  Keep the decomposed path for an incomplete sequence, an exposed or shared
  intermediate, unsupported layouts or device limits.
- **Upstream graph:** Inkling at `07ba74babd` shares stacks of normalized
  rows, omits the one-token query repeat, and reverses the weighted-sum
  operands. That graph does not match this fusion.
- **View readers:** account for views that borrow storage without a `src`
  edge, including readers in another scheduler slice. Index the enclosing
  graph's view roots once per compute invocation when a candidate reaches the
  closure check. The planned transpose's explicit source edge and the final
  output's views are compatible with fusion.
- **Contract:** normalize states directly into reusable device scratch, write
  probabilities to a separate scratch buffer, then blend without a transpose
  copy. The output can reuse storage whose last read has finished. Fixed SG16
  and SG32 use the compact blend. Score reduction uses subgroups when their
  total capacity equals the workgroup size and uses a complete workgroup tree
  otherwise. The choice of reduction can change floating-point rounding.
- **Integration:** use both normal and profiling source preparations with the
  upstream WGSL generator. Model graph construction and public ABI are
  unchanged. The prepared source receipt covers the patch and shader inputs.
- **Validation and limits:** native contracts cover dependent mixes in one
  graph, scratch reuse, external consumers, raw views across graph slices and
  workgroup-storage boundaries.
  Software WebGPU comparisons cover dependent outputs and actual partial
  subgroup packing. Full-model output and physical throughput remain
  unmeasured.
- **No-patch alternative:** retain the decomposed graph and existing kernels.
- **Removal:** retire when upstream fuses this graph with equivalent admission,
  device limits and numerical behavior. Review graph order, RMS and matvec
  reductions and storage binding rules when updating the upstream revision.

## Packed expert SITU activation

- **Patches:** `ggml-webgpu-situ-packed.patch` and
  `ggml-webgpu-situ-packed-prefill.patch`, against llama.cpp `c212d25`.
- **Purpose:** evaluate the nine materialized pointwise operations of the
  packed expert SITU activation in one WebGPU dispatch across token batches. The
  existing graph builders and indexed expert projections provide the inputs
  and consume the result through their current interfaces.
- **Scope:** contiguous F32 output of width 1152, eight selected experts, and
  a contiguous token batch that fits the device's binding and dispatch limits.
  The gate and up views must describe the first and second halves
  of each row of the same dense F32 source. Admit the exact branch order,
  original sigmoid input, and final multiplication. Retain the separate
  dispatches for other operation sequences, unsupported shapes or layouts,
  device limits, unfinished graph slices, aliased binding ranges, and any
  discarded intermediate a different consumer can observe. Views of the
  final output remain valid. The shared graph view-source index detects raw
  view readers without explicit source edges, including readers in a later
  scheduler slice.
- **Contract:** keep the four scale/bias expressions, the standard TANH clamp,
  SIGMOID, and the original multiplication order. Both storage bindings use
  the same access mode when their non-overlapping ranges share an allocation.
  The shader reads packed gate/up and writes the final value directly, without
  scratch or a model/adapter allowlist. A supported wider scope must preserve
  the same view offsets, lifetimes, binding limits, and numerical expressions.
- **Integration:** the normal and profiling recipes use the same matcher and
  embed the dedicated shader with the upstream generator. The public ABI and
  the Q8 diagnostic encoder seam are unchanged.
- **Validation and limits:** native recorder checks cover the fused dispatch,
  raw view readers, supported final aliases, and overlapping storage fallback.
  Software WebGPU checks compared packed inputs and downstream outputs,
  including scale bias, non-finite inputs and shared allocations. Floating-point
  lowering can vary across adapters. Full-model physical throughput is unmeasured.
- **No-patch alternative:** retain the existing nine-operation WebGPU graph.
- **Removal:** retire when upstream admits and fuses the same graph with
  equivalent layout, alias and numerical behavior. Recheck operation order and
  storage binding rules at each upstream update.

## Paired single-token F32 loop controller

- **Patches** `ggml-webgpu-loop-controller.patch` and
  `ggml-webgpu-loop-controller-context-normal.patch`, against llama.cpp
  `c212d25`. The profiling recipe already exposes the stock factory context.
  The later `ggml-webgpu-loop-decode-geometry.patch` specializes the dispatch
  against `7dca4a8daa`.
- **Scope** Two contiguous F32 K64/M2304/T1 matrix-vector projections sharing a
  gate, followed by the exact TANH, MUL, SUB, TANH, MUL and ADD data dependencies.
  Both projections must select the existing 256-invocation, four-row vec4
  geometry. Preserve the stock operations for unrecognized graphs, other layouts
  and limits, partial overlaps, or observable intermediates. The shared view index
  accounts for raw view readers in other scheduler slices.
- **Contract** The fallback evaluates both projections with the two-stage
  subgroup reduction or workgroup tree. With a fixed subgroup width of 16 or
  32, subgroup zero covers all 16 input vectors, using its active lane rank
  and count, and writes four rows without workgroup scratch or barriers.
  The contiguous, aligned F32 K4608/M64/T1 gate projection selects 32
  invocations in the four-row matvec shader on the same adapters. Its final
  reduction strides over shared partials by the active subgroup lane count.
  Both controller geometries use the stock TANH clamp and elementwise update
  formula. Bind disjoint ranges on the same device
  allocation using consistent storage access. When the current input and the
  result have identical ranges, a single binding reads and writes each element
  in place. The fused pass writes only the destination. WGSL permits FMA
  contraction across the fused MUL, SUB and ADD, so
  intermediate rounding can differ from the storage boundaries of separate
  passes. Subgroup packing and floating-point results can vary by adapter.
- **Integration** The normal and profiling recipes embed the same dedicated
  WGSL using the upstream generator. The planner uses the existing graph and
  matvec factory within the WebGPU backend.
- **Validation and limits** Native encoder tests cover dispatch, bindings and
  parameters, ownership and closure. Dawn/llvmpipe replay compared the emitted
  WGSL with stock, including non-finite inputs and cancellation. The direct
  subgroup geometry was also checked at reported widths of 16 and 32, for
  disjoint and in-place outputs. Physical GPU speed and full-model numerical
  behavior require target-device measurements.
- **Alternative** Retain the two projections and six pointwise passes.
- **Removal** Retire when upstream fuses this graph with equivalent numerical,
  layout and lifetime behavior. Recheck the canonical matvec factory, reduction
  and pointwise operations when updating upstream.

## Indexed Q2_0 GPU-resident weights

- **Purpose:** execute indexed Q2_0 expert operations on WebGPU when model
  loading has placed the weights there. A contiguous tensor can be
  larger than a storage binding even when it fits in a single device buffer.
- **Scope:** admit resident Q2_0 weights for the checked vector and matrix
  paths. The optional expert allocator admits the checked K1152/M2304 banks
  during file loading. An explicit tensor-buffer override uses the existing
  model parameters.
- **Contract:** bind one range when it fits, otherwise split it into two aligned,
  disjoint ranges on the same buffer. Route aligned word loads by the split
  offset. Validate limits, sizes, backing device, overlap, and matrix scratch.
  K640/M2560 matvecs can use a shorter workgroup; pipeline keys distinguish
  width, split mode and matrix tile geometry.
- **Discovery:** the existing WebGPU backend registry reports
  `ggml_backend_webgpu_indexed_q2_placement_v1` as an `int (*)()` returning 1.
  Its presence identifies the runtime implementation. Check the selected
  device's limits separately before requesting a weight placement override.
- **Integration:** apply the host, shader-library and WGSL stages in both WebGPU
  preparations at llama.cpp `c212d25ad`. Use the existing shader generator and
  argument buffer. The existing Wasm export list and CPU profiles are unchanged.
- **Validation and limits:** native contracts exercise placement rejection and
  real encoder ranges, including foreign allocations. Software WebGPU compares
  decode and prefill output with CPU references. Total GPU memory availability
  and browser model throughput require measurement on the target device.
- **No-patch alternative:** keep indexed Q2_0 on the CPU and omit optional
  placement for this shape.
- **Removal:** retire the stages when upstream can admit and bind these weights
  with equivalent layout and device checks. Review Q2_0 packing, matrix scratch,
  view ownership and indexed cache keys when updating upstream.

## Wasm SIMD Q2_0 CPU dot product

- **Patch** `ggml-wasm-q2-dot-simd.patch` against llama.cpp `07ba74babd`.
- **Scope** Use standard SIMD128 for the CPU Q2_0 × Q8_0 dot in Wasm
  preparations, including CPU operations in WebGPU profiles.
- **Contract** Expand eight packed Q2_0 bytes in element order per Q8_0
  block. Widen signed operands to 16 bits and accumulate exact integer
  products in 32 bits. Keep both Q8_0 scales and the original floating-point
  accumulation order. Retain the scalar body when SIMD128 is unavailable.
- **Validation and removal** Compile the CPU translation unit under Wasm32 and
  Wasm64 production settings. Compare packed finite data against the original
  dot, including signed scales, subnormals, and inputs at the memory boundary.
  Remove the overlay when upstream provides an equivalent standard SIMD
  implementation on the CPU backend used by Wasm.

## Wasm SIMD Q2_0 indexed CPU prefill

- **Patch** `ggml-wasm-indexed-q2-multicol.patch` against llama.cpp
  `7dca4a8daa`, after `ggml-wasm-q2-dot-simd.patch`.
- **Scope** In a CPU `MUL_MAT_ID` chunk with at least two input rows for the
  same expert, use groups of eight, four, three, or two to share the unpacked Q2_0
  block. Requires standard Wasm SIMD128. Reference execution uses the ordinary
  dot path. The following overlay can specialize single input rows.
- **Contract** Reuse the scheduler's expert assignments and Q8_0 activation
  storage. Respect both packed and strided activation layouts and scatter
  each result to its original slot and token. Share the unpack across a row
  group while preserving each output's scale and accumulation order. Keep
  the sign-extended Q2_0 values shared across rows and sum four Q2_0 × Q8_0
  products per signed 16-bit lane before widening. Each lane is within
  [-1024, 1016]. The result tile is at most 512 bytes on the stack.
- **Validation and removal** Run the indexed GGML graph with per-slot and
  broadcast input, strided Q8_0 views, skipped routes, uneven expert groups,
  and single-token inference. Compare complete outputs with the one-row
  path in both Wasm widths. For the narrow integer sums, also compare full
  output and workspace against the previous grouped implementation across
  decode, short and long prefill, and eight routes to one expert. Remove
  when upstream provides equivalent grouped Q2_0 CPU prefill with bounded
  workspace.

## Wasm SIMD Q2_0 output-row reuse

- **Patch** `ggml-wasm-q2-output-row-reuse.patch` against llama.cpp
  `7dca4a8daa`, after `ggml-wasm-indexed-q2-multicol.patch`.
- **Scope** Use standard Wasm SIMD128 for a CPU `MUL_MAT_ID` chunk with one
  input column, including one-column remainders after grouped prefill. Require
  at least 16 output rows and a dot width of at most 4096. Reference execution,
  other layouts selected by the CPU dispatcher, and out-of-range shapes use
  their existing paths.
- **Contract** Read the selected Q8_0 input using the existing packed or
  strided layout. Pack its bytes into bitplane order once per output tile and
  use its integer sum to remove the Q2_0 code offset. Keep both Q8_0 scales,
  the Q2_0 scale, and the original floating-point accumulation order. The
  packing uses at most 6 KiB of fixed stack space and keeps the weight layout,
  graph workspace, expert routing, and thread partitioning.
- **Validation and removal** Compare complete `MUL_MAT_ID` output in Wasm32
  and Wasm64 with the existing dot path, including per-slot and broadcast
  input, strides, group tails, skipped routes, and the width and tile bounds.
  Remove when upstream provides equivalent single-input Q2_0 reuse with
  bounded workspace.

## IQ4_NL indexed prefill with one or two columns

- **Patch** `ggml-webgpu-iq4-binned-prefill.patch` against llama.cpp
  `7dca4a8daa`, after the wide expert live grid and paired half staging.
  Apply `ggml-webgpu-iq4-short-binned-prefill.patch` at `ee4671584c` for the
  additional 128-expert layout.
- **Scope** Select the existing K32/M128 live-grid IQ4_NL path for K640,
  M2560, 512 experts, 10 per-slot inputs and 39–90 tokens. Require a single
  weight binding, aligned inputs, half accumulation, and both scoped pipelines
  and indirect records. Other invocations retain the ordinary indexed path.
- **Short projection** The additional patch admits K1152/M2304, 128 experts,
  eight per-slot inputs and 12–32 tokens with one or two weight bindings.
  It uses the existing M128 live grid with K32 or K64 and requires default or F16 accumulation.
  The optional pipeline cache distinguishes gather geometry from the K and
  weight-window layout of the sparse kernel. A rejected optional pipeline
  leaves the ordinary live grid available.
- **Contract** Write one- and two-column descriptors from the end of the
  existing tile arena, leaving the other descriptors at the start. The same
  queue executes the gather before both consumers through offsets 0 and 12
  of one 24-byte buffer. Preserve the output layout, half conversion and
  ascending-K accumulation. The sparse consumer stages at most two
  activations, with 2,592 bytes of workgroup storage after WebGPU rounding.
  Refresh the graph and use the ordinary path if scoped creation waits.
- **Validation and removal** Check emitted pipelines, independent indirect
  counts, resource and shape fallbacks, and arena reuse. Replay the product
  WGSL for sparse, dense and mixed routes, including empty and skipped slots.
  Remove when upstream handles equivalent sparse indexed tiles.

## Wasm SIMD Q8 activation conversion

- **Patch** `ggml-wasm-q8-quantize.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Use SIMD128 for generic CPU Q8_0 and Q8_1 activation conversion
  in Wasm. Reference quantization, builds without SIMD, and fast-math builds
  use their existing implementations.
- **Contract** Preserve the scale, per-element rounding away from zero at
  a half-integer, the Q8_1 signed sum, and the packed bytes. Use the
  reference converter for blocks with a nonfinite maximum or inverse scale.
  Store the 32 rounded bytes directly in the original output block.
- **Validation and removal** Compare packed bytes with the reference in
  Wasm32 and Wasm64, including values immediately adjacent to half-integers,
  extreme scales, and unaligned storage. Check the conversions through dense
  and indexed CPU products. Remove when upstream's Wasm CPU configuration
  provides SIMD conversion with the same rounding contract.

## Wasm SIMD Q8_K activation conversion

- **Patch** `ggml-wasm-q8-k-quantize.patch` against llama.cpp `7dca4a8daa`,
  after `ggml-wasm-q8-quantize.patch`.
- **Scope** Apply SIMD128 to generic CPU Q8_K activation conversion in Wasm.
  Preserve reference quantization and builds without SIMD128 or with fast math.
- **Contract** Use the sign of the first maximum magnitude, the reference
  ties-to-even rounding, and the same signed sums for each 16-value group.
  Write directly to the existing block and preserve its zero-block behavior.
  Nonfinite input or inverse scale uses the reference implementation.
- **Validation and removal** Compare the complete blocks in Wasm32 and
  Wasm64 with the reference, including opposite-sign ties, zero blocks,
  nonfinite values and half-integer rounding. Check dense and indexed GGML
  products that consume Q8_K. Remove when upstream provides equivalent
  SIMD conversion in the generic Wasm CPU configuration.

## Wasm SIMD Q4_K CPU dot

- **Patch** `ggml-wasm-q4-k-dot.patch` against llama.cpp `7dca4a8daa`,
  after `ggml-wasm-q8-k-quantize.patch`.
- **Scope** Specialize the existing generic CPU Q4_K by Q8_K dot for
  standard SIMD128 without fast math. Continue to use the generic
  implementation on other configurations.
- **Contract** Decode the nibbles in registers and combine the four
  products assigned to each of the original eight lanes before widening.
  Preserve scale and minimum correction, floating-point accumulation order,
  tensor layouts, and graph workspace.
- **Validation and removal** Compare complete dense and indexed GGML
  product outputs in Wasm32 and Wasm64, including multiple block widths,
  nonaligned data, and the extremes of the packed inputs. Remove when
  upstream's generic Wasm CPU configuration provides an equivalent dot.

## Wasm SIMD IQ3_S CPU dot

- **Patch** `ggml-wasm-iq3-s-dot.patch` against llama.cpp `7dca4a8daa`,
  after `ggml-wasm-q4-k-dot.patch`.
- **Scope** Specialize the generic CPU IQ3_S by Q8_K dot for standard
  SIMD128 without fast math. Other configurations keep the generic loop.
- **Contract** Use the existing IQ3_S codebook, expand its sign bits into
  vector lanes, and sum each scaled group in signed 32-bit integers. Keep
  the per-block floating-point multiply and accumulation order, tensor
  layouts, and graph workspace.
- **Validation and removal** Compare packed dots and complete dense and
  indexed GGML outputs in Wasm32 and Wasm64 with the prior implementation.
  Remove when upstream's generic Wasm CPU configuration provides an
  equivalent dot.

## Wasm SIMD IQ4_XS and IQ4_NL CPU dots

- **Patch** `ggml-wasm-iq4-dot.patch` against llama.cpp `7dca4a8daa`,
  after `ggml-wasm-iq3-s-dot.patch`.
- **Scope** Use standard SIMD128 in the generic CPU IQ4_XS by Q8_K and
  IQ4_NL by Q8_0 dots. Keep the existing loop on other builds and with
  fast math.
- **Contract** Decode low and high nibbles with the shared IQ4 codebook.
  Keep all dot accumulation in signed 32-bit lanes and preserve the
  32-value groups, the per-group scales and floating-point update order.
  The original layouts and graph workspace remain in use.
- **Validation and removal** Compare packed dots and complete dense and
  indexed GGML products in Wasm32 and Wasm64, including extreme codes and
  signed Q8 bytes. Remove when the generic upstream Wasm CPU configuration
  provides equivalent vectorized dots.

## Wasm SIMD Q6_K CPU dot

- **Patch** `ggml-wasm-q6-k-dot.patch` against llama.cpp `7dca4a8daa`,
  after `ggml-wasm-iq4-dot.patch`.
- **Scope** Specialize generic CPU Q6_K by Q8_K dots for standard
  SIMD128 without fast math. Other configurations keep the existing loop.
- **Contract** Assemble the two weight planes in vector registers and fold
  the original two products per lane within each 16-value scale group.
  Preserve the eight integer accumulation lanes and their floating-point
  updates, activation and weight layouts, and graph workspace.
- **Validation and removal** Compare packed dots and complete dense and
  indexed GGML products with the generic loop in both Wasm widths, including
  maximal signed codes and scales. Remove when the generic upstream Wasm
  CPU configuration provides an equivalent vectorized dot.

## Indexed Q2_0 decode subgroups

- **Patch** `ggml-webgpu-indexed-q2-subgroup-matvec.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Select the existing independent subgroup shader for indexed
  Q2_0 K1152/M2304, eight selected experts, F32 activations and output, and
  one token. Require a single checked weight binding and logical subgroup
  width 16 or 32. The ordinary cooperative shader can use 128 invocations
  for this shape when the subgroup limits allow it.
- **Contract** Reuse the existing indexed kernel factory, binding and dispatch
  checks, and decoder for 18-byte GGML blocks. Each independent subgroup
  reduces four rows. The reduction order can change. Retain the cooperative
  shader for split weights and unsupported subgroup ranges, and 256 invocations when
  optimized geometry is unavailable. Keep placement and prefill paths.
- **Validation and removal** Verify encoded geometry and binding ranges for
  both providers. Compare factory shaders against independent FP64 results
  on packed weights with repeated, missing, and boundary expert IDs.
  Remove the overlay when upstream provides equivalent checked indexed
  Q2_0 specialization and fallback.

## BF16 small-M prefill register tiles

- **Patch:** `ggml-webgpu-bf16-small-m.patch`, against llama.cpp `c212d25`.
- **Scope:** ordinary BF16 × F32 → F32 matrix multiplication with K=10240,
  M=4, N=5–128 and one batch. Source overlap and subgroup matrix paths retain
  their existing tiles. The host continues to route N≤4 through matvec.
- **Contract:** reuse the existing 4×32 output tile with a 32-invocation
  workgroup and TK8. Keep packed BF16 storage, f16 staging, ascending K
  accumulation in F32, binding layout, and dispatch dimensions. The existing
  pipeline key and label distinguish the geometry. The kernel requires 576
  bytes of workgroup storage and allocates no additional buffers.
- **Integration:** apply this header-only selection in the ordinary and
  profiling WebGPU recipes after the F32 small-M specialization.
- **Validation and limits:** the complete-provider recorder verifies selection,
  dispatch, cache isolation and fallback. The expanded software WebGPU
  comparisons covered bitwise output and guard equality, including padded
  strides and partial column tiles. Timing used N=32, 96 and 128. Physical-device
  and full-model throughput remain unmeasured.
- **Removal:** retire the extension when upstream supplies an equivalent BF16
  geometry. Review its conversion, accumulation order and dispatch on pin changes.

## Q4_0 GEGLU prefill projection fusion

- **Patch** `ggml-webgpu-q4-prefill-geglu.patch` against llama.cpp
  `7dca4a8daa`, applied after the optional matvec fusion overlays in both
  WebGPU recipes.
- **Scope** Fuse two dense Q4_0 × F32 projections of the same input and
  split GEGLU for K2560/M10240/N128, one batch and default precision. The
  fused dispatch computes 64 × 32 output tiles with 64 invocations and
  10,240 bytes of workgroup storage. It shares the F16 input tile and
  accumulates each projection in F32 in ascending K order.
- **Contract** Keep the separate operations when either projection has an
  external reader, tensor storage overlaps, aligned weight prefixes differ,
  the device uses subgroup matrix kernels, limits are insufficient, or the
  optional pipeline is rejected. On cold creation, recheck the live graph,
  input bindings and readers before using the selected pipeline. Index live
  projection readers lazily for eligible graphs, including graphs with a
  warm pipeline. The fused dispatch adds no persistent GPU allocation or
  weight copy.
- **Validation and removal** Check both provider modes for dispatch selection,
  binding offsets and sizes, cold graph changes and fallback. Compare all
  outputs and buffer guards against separate operations in software WebGPU.
  Physical-device and full-model prefill time require separate measurement.
  Remove when upstream supplies equivalent checked projection fusion.

### Q4_K SwiGLU prefill projection fusion

- **Patch** `ggml-webgpu-q4-prefill-swiglu.patch` against llama.cpp
  `ee4671584c`. Apply after the Q4_0 GEGLU and four-value staging overlays.
- **Scope** Fuse the two dense Q4_K × F32 projections of one input and
  their split SwiGLU at K6656/M19968/N128, one batch and default precision.
  Reuse the ordinary Q4_K staging, with 64 invocations and 10,240 bytes of
  workgroup storage for a 64 × 32 output tile.
- **Contract** Reuse the checked fusion matcher, reader checks, and optional
  pipeline lifecycle. This mode uses independent weight block offsets. The
  20-word uniform and optional cache entry are specific to Q4_K SwiGLU.
  Recheck the layout, bindings and graph readers after a cold pipeline wait.
  Each output keeps the original ascending-K F32 accumulation and activation.
- **Validation and removal** Check both providers and compare actual emitted
  kernels on the complete synthetic projection. Target-device and end-to-end
  prefill performance require separate measurement. Remove when upstream
  provides equivalent checked fusion or retain the separate upstream kernels.

### Compact Q4_K SwiGLU prefill projections

- **Patch** `ggml-webgpu-q4-shared-prefill-swiglu.patch` against llama.cpp
  `78ab1ed`, after the Q4_K prefill SwiGLU overlay.
- **Scope** Two dense Q4_K K2048/M512 projections sharing one contiguous F32
  activation at N17, N35 or N128, followed by split SwiGLU. Require default
  precision, a closed subgraph and disjoint binding ranges. Keep separate
  pipeline keys for the three tile geometries and the existing K4
  specialization.
- **Contract** Use the ordinary paired F16 staging and ascending-K F32
  accumulation, with two packed weight bindings and one activation panel.
  At N128, a 32 × 64 tile covers twice as many token columns per weight
  panel and uses 8 KiB of workgroup storage.
  Guard activation loads on partial N tiles, and revalidate the graph and
  bindings after optional pipeline creation. The source weights and graph
  allocation have the existing layout.
- **Validation** Cover the admitted tiles, binding offsets, profile records,
  limits, rejection and cold graph changes through the provider. Software
  WebGPU replay with two pairs of real shared expert weights matched all
  outputs and measured a shorter isolated projection group. Physical-device
  and full-model prefill performance require separate measurement.
- **Removal** Use the two stock matmuls and split SwiGLU until upstream can
  fuse them with the same numerical and layout contract.

## Dense Q4_K SwiGLU projection fusion

- **Patches** `ggml-webgpu-dense-q4-swiglu.patch` against llama.cpp `c212d25ad`
  and `ggml-webgpu-dense-q4-swiglu-lfm.patch` against `07ba74babd`.
  The latter admits both K2048 widths, including M7680 from `7dca4a8daa`.
  Apply `ggml-webgpu-dense-q4-swiglu-requested.patch` after the shape extension
  and the paired IQ3_S graph encoder overlay.
- **Scope** Fuse two dense Q4_K × F32 matvecs with the same F32 input and
  their split SwiGLU into one dispatch. Admission covers K6656/M19968,
  K2048/M10752 and K2048/M7680, with one token, one batch, and ordinary
  independent matvecs with either the same fixed subgroup width of 16 or 32,
  or both requesting an explicit width of 16. The encoder supplies dimensions
  in the uniform block. The four-row reduction and activation approximation
  follow the ordinary shaders. The projections share input sums for Q4_K
  minimum offsets while keeping the same accumulation order.
- **Contract** Check the graph closure, raw view readers, GPUBuffer ownership,
  alignment and live ranges. Equivalent separate operations are available
  for other shapes, observable intermediate values, overlapping live ranges
  and rejected optional pipelines. Recheck the graph after cold creation,
  invalidating the shared view index and retrieving current operands before
  encoding a fallback after an attempted creation.
- **Integration** The normal and GPU-profiling recipes specialize the same
  WGSL. The explicit-width variant uses `@subgroup_size(16)` and a separate
  cache entry. Keep the explicit width when retrying with ordinary weight
  loads after rejection of the aligned variant. The optional cache uses the
  existing device generation and error scopes. The public ABI and GGML
  tensor storage format are unchanged.
- **Validation and limits** The complete-provider contract checks dispatch,
  bindings, and fallback for raw views, aliasing and scope rejection. In a
  software WebGPU comparison over real-size packed Q4_K weights, the fused
  chain cut isolated GPU time by about 10–13% across both subgroup widths.
  The normal Wasm ABI used the fused dispatch and produced identical output
  in a synthetic graph with the same weights. Physical-device and full-model throughput
  remain unmeasured.
  The K2048/M7680 extension reuses the same pipeline and adds adjacent
  shape and binding-capacity checks. Cover explicit-width cache isolation,
  rejection to separate matvecs and replanning after a cold request.
  The emitted fused dispatch matched the independent full-shape numerical
  reference in software WebGPU replay with both reported widths.
- **Alternative and removal** Use the two independent matvecs and separate
  SwiGLU until upstream can fuse them with equivalent numerical and lifetime
  behavior. Review Q4_K packing, graph closure and the independent subgroup
  reduction when updating upstream.

### Cooperative Q4_K SwiGLU for narrow output rows

- **Patch:** `ggml-webgpu-dense-q4-swiglu-cooperative.patch` against llama.cpp
  `78ab1ed`, after the dense SwiGLU and narrow matvec overlays.
- **Scope:** fuse two K2048/M512 Q4_K projections and split SwiGLU that
  share one F32 activation row. Both ordinary projections must select the
  cooperative subgroup matvec with WG128. Require a fixed advertised
  subgroup width of 16 or 32 and 4,096 B of workgroup storage.
- **Contract:** keep each projection's lane-to-block mapping, scalar subgroup
  sums and order of subgroup partials. Reuse the activation loads and
  combine both results with the existing SwiGLU formula. Keep the
  independent fusion in its own pipeline cache entry. Cold creation
  revalidates the graph and bindings. When the cooperative path is
  unavailable, dispatch the ordinary projections and SwiGLU.
- **Validation:** normal and profiling provider tests cover dispatch and
  profile labels, aliasing, observed outputs, the storage limit, cold
  changes and cache isolation. The Qwen4-35B-A3B Q4_K_M metadata-only graph
  selected the fusion in all 40 layers after scheduler allocation with
  recorded WebGPU limits. Software WebGPU replay with real packed weights
  matched the ordinary F32 outputs and sped up the isolated projection
  group. Physical-device and full-model throughput are unmeasured.
- **Removal:** use the ordinary projections when the optimization is
  dropped. Remove the overlay when upstream supplies equivalent fusion.

### Indexed Q4_K gate/up and SwiGLU

- **Patch:** `ggml-webgpu-indexed-q4-swiglu.patch` against llama.cpp `78ab1ed`,
  applied after the cooperative dense SwiGLU overlay.
- **Scope:** fuse adjacent K2048/M512 Q4_K projections with 256 experts,
  eight selected routes and one shared F32 input token. Both projections
  must use the same IDs and the ordinary fixed SG32 independent matvec.
  Each packed weight bank must fit in one storage binding. Smaller limits
  use the ordinary split-weight matvecs and SwiGLU.
- **Contract:** keep the ordinary lane assignment, F32 accumulation and
  subgroup sums. Skip `-1` routes as in the separate projections. Check
  the closure, raw tensor views and physical ranges, and revalidate after
  optional pipeline creation. The fused path writes only the SwiGLU result
  and introduces no new persistent allocations or weight copies. The graph
  allocator still reserves the ordinary intermediate tensors.
- **Validation:** normal and profiling transfer tests exercise bindings,
  fallback, cold revalidation and reuse of the compiled pipeline. A recorded
  WebGPU device and the real scheduler admit all 40 Q4_K pairs in the
  inspected Qwen4 Q4_K_M graph. Software WebGPU replay over selected real
  expert weights preserves F32 output bits for the tested subgroup geometry.
  Physical-device and full-model throughput are unmeasured.
- **Removal:** use the separate indexed matvecs and split SwiGLU when the
  optimization is removed or upstream supplies equivalent checked fusion.

### Indexed Q4_K SwiGLU for short batches

- **Patch:** `ggml-webgpu-indexed-q4-swiglu-short-batch.patch` against llama.cpp
  `78ab1ed`, extending the indexed Q4_K gate/up overlay above.
- **Scope:** admit two to eight input tokens for the same closed graph and fixed
  SG32 geometry. Group each token and routed slot into one dispatch. Use the
  existing WebGPU bank split when the full bank exceeds the device binding
  limit and both banks fit in two aligned windows. This also applies to ordinary
  short prefills with the admitted shape.
- **Contract:** compute each output with the T1 F32 reduction and SwiGLU order.
  The ordinary short-batch matrix path rounds intermediates to F16. The two
  paths can differ numerically. Bound the strided top-k ID region and check
  both complete bank ranges for aliasing before using any windows. Recheck the
  graph, bindings and shader variant after a cold pipeline attempt yields.
- **Validation:** exercise both bank layouts, padded IDs, partial banks, cold
  fallback and dispatch shape in the native WebGPU transfer test. Compare the
  emitted shader with the T1 output on real Q4_K weight slices. A recorded
  allocation of the Qwen4 Q4_K_M graph confirms selection at T2–T8. Physical
  device throughput and end-to-end token parity remain to be measured.
- **Removal:** use the separate indexed matrix operations and SwiGLU for short
  batches when equivalent upstream fusion is available.

### Indexed Q4_K SwiGLU for short and medium prefill

- **Patch** `ggml-webgpu-indexed-q4-prefill-swiglu.patch` against llama.cpp
  `79513e8f`, after the existing indexed projection and fusion overlays.
- **Scope** Fixed SG32 Apple devices without subgroup matrices, K2048/M512,
  256 experts, eight routes and 20,752 bytes of workgroup storage. At 32 and
  36 tokens, the original gather needs a workgroup of 256. The 48 other
  widths from 9 through 60 excluding 17 and 35 use the ordinary indexed
  gather shader with a workgroup of 1024. Require a device limit of 1024
  invocations and support for 1024 threads along X for those widths.
  Keep the transposed indexed projections at 17 and 35 tokens.
  Each Q4_K bank must fit one binding and F32 activations must support aligned
  vec4 loads. Split banks, nondefault precision, external readers, overlapping
  bindings and unsupported devices or widths retain their existing paths.
- **Contract** Use the ordinary indexed matrix path's ascending-K F16
  accumulation and split SwiGLU expression. Gather routes once and share the
  two decoded weight panels and activation staging in a second dispatch. Tiles
  with one to four columns use the same scalar K order with one row per lane.
  Keep the original weight bytes and graph allocator's intermediate storage.
- **Resources** Keep the original per-width optional cache entries for 32
  and 36 tokens. With 256-byte alignment their scratch buffers use 4,100 and
  4,368 bytes. All 48 additional widths share a single optional cache entry
  with two pipelines and one scratch buffer per device generation. The
  maximum of 480 slots and 263 tiles needs 5,208 bytes at that alignment.
  Compute the live bindings and grids for each invocation. Admit only grids
  with exactly eight workgroups per allocated descriptor. This keeps the
  length load in bounds even for inactive tiles on a second grid row.
  Recheck graph,
  width, readers, placement and capabilities after cold validation.
  Memoize validation and allocation rejection and fall back to the original
  path. Consecutive gather/consumer pairs reuse scratch on the same ordered
  queue. Warm execution adds no readback or wait.
- **Validation** Native transfer tests cover both projection orders, each
  admitted width, reuse across alternating widths, exact binding and
  parameter ranges, 2D grids, cold mutations and rejection. Normal and
  diagnostic providers must emit the same measured shaders. Physical Apple
  comparisons used real Q4_K weights, synthetic activations and reconstructed
  or synthetic routes. They cover gathering through SwiGLU. Model prefill
  and time to first token require separate measurements.
- **Alternative and removal** The upstream path supports this graph using
  two gathers, two projections and split SwiGLU. Retain that path when the
  graph or device does not qualify. Remove the overlay when upstream supplies
  equivalent exact fusion. The overlay does not change the input batches.

### Packed single-token indexed Q4_K SwiGLU

- **Patch:** `ggml-webgpu-indexed-q4-swiglu-packed-r8.patch` against llama.cpp
  `78ab1ed`, using the existing indexed gate/up closure and single-bank checks.
- **Scope:** each logical subgroup shares aligned F32 activation loads across
  eight gate/up rows from two original tiles in the single-token path. The
  shader keeps each row's subgroup slot, the packed Q4_K weights and the
  accumulation order at the same effective subgroup geometry.
- **Fallback:** check the physical binding, uniform input offset and device
  support for unpacking packed 8-bit integers. If the pipeline is unavailable or the
  current binding no longer qualifies after a cold yield, try the original
  four-row fusion with the current graph and binding information. A graph that
  no longer meets the fusion conditions follows the separate operations.
- **Verification:** exercise aligned and unaligned bindings, the fallback
  on pipeline rejection and binding changes during a cold attempt. Replay the
  emitted shader with real Q4_K expert weights. Physical device throughput is
  measured separately from the shader replay.
- **Removal:** remove the variant when upstream supplies its equivalent.

### Paired weight loads in packed single-token Q4_K SwiGLU

- **Patch:** `ggml-webgpu-indexed-q4-swiglu-raw-vec2.patch` against llama.cpp
  `78ab1ed`, layered on the packed eight-row gate/up fusion.
- **Scope:** read adjacent 32-bit words with `vec2<u32>` in the two original
  Q4_K banks on the single-token SG32 path on Apple adapters,
  where the load width was measured. Require 8-byte-aligned binding offsets
  and lengths. Keep each 144-byte block in its original location, with the
  same offsets and accumulation order. The two-row projection patch above
  changes the workgroup size and dispatch for this path.
- **Fallback:** use the packed scalar-weight shader on other adapters, when
  either binding is unsuitable, or when the vector shader is rejected.
  Recompute the graph plan and binding checks after a cold pipeline creation.
  Existing four-row and unfused paths still handle graphs outside the packed
  fusion contract.
- **Verification:** exercise full-bank dispatch, warm cache, alignment
  boundaries, cold binding changes, and pipeline rejection in both providers.
  Measure physical device throughput separately from compiler and numeric checks.
- **Removal:** remove this variant when upstream supplies equivalent loads.

### Independent indexed expert down projection for short batches

- **Patch:** `ggml-webgpu-indexed-down-short-batch.patch` against llama.cpp
  `78ab1ed`. Use the existing independent indexed matvec for two to eight tokens
  on K512/M2048 Q4_K, Q5_K and Q6_K banks with 256 experts and eight routes.
- **Contract:** each workgroup computes rows for one token and one routed
  slot using the existing single-token F32 reduction. Bound the full input,
  strided ID and output views. Keep the existing split-weight windows where
  needed. Scaled operations, nonstandard layouts and unsupported subgroup
  capabilities stay on the generic matrix path. That path uses F16 staging
  and can round differently.
- **Validation:** check native dispatch and strided binding bounds in normal
  and profiling configurations. Compare the generated shaders against the
  single-token reference on actual packed expert weights. Hardware speed and
  full-model token parity require independent measurements.
- **Removal:** use the upstream indexed matrix path when it provides
  equivalent short-batch execution.

### Aligned headers for wide Q4_K SwiGLU

- **Patch** `ggml-webgpu-dense-q4-swiglu-aligned-headers.patch` against
  llama.cpp `7dca4a8daa`, applied after both dense Q4_K fusion overlays.
- **Scope** Use an aligned-header variant for K6656/M19968 only. That
  shape reuses the containing word for both half scales and reads the
  three scale/minimum words directly. K2048/M10752 keeps the ordinary variant.
- **Contract** Keep the converted half values, arithmetic order, bindings,
  uniforms and buffer sizes. The variant has a separate optional cache entry
  per fixed subgroup width. An attempt in progress uses the separate
  operations without waiting. A definite validation rejection can reuse
  the ordinary fused pipeline. Cold creation still invalidates the view
  index and rechecks the shape and bindings.
- **Validation and removal** Check cache selection and rejection in both
  provider modes, and compare the generated WGSL with the guarded software
  replay. Physical-device speed remains unmeasured. Remove this overlay when
  upstream uses equivalent aligned loads for the wide fusion.

### Dense Q2_0 SwiGLU projection fusion

- **Patch** `ggml-webgpu-dense-q2-swiglu.patch` against llama.cpp
  `7dca4a8daa`. Apply after the Q2_0 scalar matvec and dense Q4_K SwiGLU
  overlays. Reuse the existing dense SwiGLU shader embedding.
- **Scope** Fuse two K5120/M17408 Q2_0 projections and split SwiGLU when
  they share the same F32 input for one token and one batch. Require the
  existing graph closure, disjoint physical ranges, and ordinary independent
  matvec selection at fixed subgroup width 16 or 32.
- **Contract** Use a separate optional cache per weight format. Retain
  each projection's packed decoder and accumulation order and share the
  F32 input across them. Keep the original buffers, bindings and uniforms.
  Recheck the graph and weight format after cold pipeline creation.
- **Validation and removal** Check graph, bounds and optional pipeline
  lifetime in both provider modes. Compare each output and the whole fused
  chain against the three ordinary dispatches on software Vulkan. Physical
  full-width SG32 and model performance remain unmeasured. Remove when
  upstream fuses equivalent Q2_0 projections. The ordinary three dispatches
  remain available without the overlay.

## Indirect dispatch for indexed prefill

- **Patches** `ggml-webgpu-indexed-live-grid.patch` and
  `ggml-webgpu-indexed-quant-live-grid.patch` against llama.cpp `c212d25ad`;
  `ggml-webgpu-indexed-iq4-partial-prefill.patch` against `07ba74babd`.
- **Scope** Use the existing 32-slot gather to write an indirect grid for
  K640/M2560/E512 Q2_0 with split bindings and K2816/M1408/E48 or E128 paired
  Q4_0 with a single binding. The second patch covers aligned, contiguous
  IQ4_NL and F32-accumulating NVFP4 with one weight binding, E128, eight
  selected experts, and the existing 64-row grid. It accepts the K2304/M2304
  broadcast and K1152/M2304 per-slot projections with either K tile.
  IQ4_NL also uses live dispatch on batches of 2 through 127 tokens,
  including the original 32-row tile when workgroup storage limits the
  shader choice. Q2_0, Q4_0, and NVFP4 require 128 tokens.
  Require F32 input and output and room for the upper grid bound in one dimension.
  Reuse the original matrix shader and its precision and tensor layouts.
- **Lifetime** Share one 12-byte storage and indirect buffer on one device.
  Every gather overwrites all three arguments before its matrix dispatch.
  Submission batches keep each pair together and share an ordered queue.
  The first eligible graph issues scoped buffer creation and uses direct
  dispatch. Later graphs use the indirect path once all three scope callbacks
  successfully validate the buffer. Pending or rejected creation uses direct
  dispatch. No GPU completion or readback is added to graph encoding.
- **Integration** Use the same gather source and patch in ordinary and
  profiling builds. The cache distinguishes the direct and indirect gather
  variants. Profiling continues to time the gather and matrix dispatches
  separately. The public ABI and model weight placement stay the same.
- **Validation and limits** Check pending initialization, same-queue reuse,
  device and shape fallback, and zero valid experts. Software WebGPU tests
  compared both paths bit-for-bit with a CPU reference for the Q2_0 split and
  E48 Q4_0 fixtures. The same comparison used real IQ4_NL and NVFP4 weight
  slices, including routes with no unused tiles. Complete-provider tests
  check the added layouts at their full dimensions. Each E128 single-binding
  layout still requires its original weight binding capacity. Prefill time
  on physical adapters depends on routing and how many
  empty workgroups the direct grid would submit.
- **Alternative and removal** Retain the direct upper-bound grid until
  upstream can dispatch only the active indexed tiles. Review the gather
  descriptor width, scope semantics and queue submission boundaries on updates.

## Raw-view readers of fused intermediates

- **Patch** `ggml-webgpu-fusion-intermediate-views.patch` against llama.cpp `c212d25ad`.
- **Scope** Preserve the stored values read through raw views of RMS norm and
  scale chains, F32 matvec epilogues, and intermediate MoE adds. A raw view
  can share storage without a source edge counted by upstream's fusion check.
- **Contract** Consult the existing lazy view-source index for the intermediate
  values that the selected shader would omit. A view of the value the shader
  writes remains eligible, including an in-place final MUL that writes the
  entire RMS result range with the same layout. A raw view of the unary result can still use the
  two-operation scale fusion, and the RMS preference checks the same eligible
  three-operation plan. Graph slices share the visit set, including later
  readers. The index enumerates occupied slots using the used bitset and keeps
  the existing invalidation at the cold optional-pipeline boundary.
- **Integration and validation** Apply the admission checks in both WebGPU
  preparations. Complete-provider fixtures check the same graphs as one batch
  and as separate producer and reader slices, including terminal view and
  shorter-fusion controls. Shader source, bindings, and the public ABI retain
  their existing contracts.
- **Alternative and removal** Use the separate operations until upstream
  checks view-only uses of discarded storage across scheduler splits. Review
  visited-set ownership, aliases and which outputs the fused shaders write when
  updating upstream.

## Compact workgroups for a single argsort tile

- **Patches** `ggml-webgpu-argsort-compact-workgroup.patch`,
  `ggml-webgpu-argsort-score-cache.patch`, and
  `ggml-webgpu-argsort-trim-padding.patch`.
- **Scope** For 128, 256 or 512 source values that fit into a larger single tile,
  use one invocation per source value. Use the same rule for argsort and top-k.
  Bound the original network width by compute invocations, the X dimension and
  workgroup storage. Build the merge pipeline only if the dispatch needs it.
- **Contract** Compare the same live pairs in the same order, including later
  stages that can affect NaN and equal-value ordering. In those stages the
  omitted upper blocks contain only sentinels. The cache distinguishes the
  network width, the physical workgroup width, and the sort order. Preserve
  the existing global buffers, bindings, tile count, and multi-tile merge path.
- **Score staging** Full descending F32 sorts of 256 items with one lane per
  item can store each original score and its index in workgroup memory. This adds 1 KiB of
  workgroup storage and requires no global buffers. The pipeline key
  distinguishes this layout from ascending sorts and partial top-k.
- **Padding stages** Full 256-item sorts with at least 128 rows can stop at the
  256-item stage of the 512- or 1024-item network. Later descending merges
  leave ordered rows and their tie order unchanged. Scan the raw input for
  NaN and run the full network for any row that contains one. The two flags
  account for another 32 bytes under WebGPU's workgroup storage limit.
- **Validation and removal** Exercise production selection, uniform layout,
  cache reuse and multi-tile fallback in both providers. Compare the emitted
  kernels against the original GPU output and a CPU implementation of the
  padded network. Use the pinned upstream sort when the overlay is omitted.
  Remove this patch when upstream prunes equivalent padding and loads merge
  pipelines on demand.

## WebGPU sort merge heads and top-k scratch

- **Patches** `ggml-webgpu-argsort-buffer-size.patch` and
  `ggml-webgpu-argsort-merge-heads.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Size both TOP_K index regions from the first-stage retained indices,
  keeping full regions for ARGSORT. Reuse live heads in each merge chunk and
  read only the run that advances. Keep the comparator and tie ordering.
- **Integration** Apply after compact workgroups in both WebGPU recipes and
  embed the prepared merge shader. Existing scratch alignment still applies.
- **Validation and removal** Check the real allocator, encoded binding spans,
  merge dispatches, and both embedded providers. Compare ascending and
  descending merge outputs with a bounded reference on software WebGPU.
  Use the original reservation and merge until upstream provides equivalent
  bounds and sizing. Remove each patch independently when covered upstream.

## Vector Flash Attention mask workgroups

- **Patch** `ggml-webgpu-flash-mask-block-workgroup.patch` against llama.cpp `c212d25ad`.
- **Scope** Cap the mask classifier workgroup at 32 invocations for vector
  attention tiles of up to 32 keys. Smaller device limits still apply. The
  cache distinguishes the mask tile and workgroup widths.
- **Contract** Use the existing shader and one workgroup per mask tile. The
  extra invocations on wider workgroups contributed only neutral reduction
  values. Preserve the three mask states, grid, uniform words, storage
  bindings, scratch region and the consuming attention pipeline.
- **Validation and removal** Check real mask dispatch selection in both
  providers and replay emitted kernels with complete tiles, tails, padding,
  separate heads and batches, and F16 special values. Use upstream's original
  width in the absence of the overlay. Remove the patch when upstream bounds
  classifier work by the tile width with equivalent outputs.

## Long vector Flash Attention masked tiles

- **Patch** `ggml-webgpu-vector-attention-mask-bitset.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Specialize masked single-query vector attention at 16,384 or more
  KV rows, with F32 query and output, direct F16 K and V, and both head
  dimensions equal to 128. Require space for the original 32-row tile and the
  new workgroup masks. Cache the specialization separately.
- **Contract** Read the existing three-state tile classification in batches of
  up to 32 candidate tiles per split. Skip fully blocked tiles and visit the
  others in their original order. Keep partial masks, sinks, split geometry,
  softmax accumulation, buffers, and bindings. The workgroup masks require
  eight bytes of shared storage, with a 16-byte allowance in admission.
- **Validation and removal** Check selection and emitted WGSL in both
  providers and replay the compiled kernels with dense, partial, and wrapped
  masks. Use the original loop for other layouts and lengths. Remove the patch
  when upstream vector attention skips fully masked tiles with equivalent
  layout and arithmetic guarantees.

## Two query heads per vector Flash Attention workgroup

- **Patch** `ggml-webgpu-vector-attention-head-pair.patch` against llama.cpp
  b12973. Applies in normal and GPU profile builds.
- **Scope** Single-query, single-batch D256 attention with 16 F32 query heads,
  two direct F16 KV heads, F32 output and one shared F16 mask. Require at least
  16,384 KV rows, 32-row tiles, a fixed 16- or 32-lane subgroup, and no sinks,
  ALiBi, softcap or indexed bias.
- **Contract** Reuse the lane's direct K/V values for the two adjacent query
  heads. Keep independent score, softmax and output accumulators in the
  existing arithmetic and storage order. Split workgroups are halved, and
  the classifier, reducer, scratch layout, bindings and uniforms are reused.
  The 5,520-byte workgroup budget covers both Q/O rows and score rows, the mask,
  the declared direct-path scale cache, and a 16-byte allowance for the bitset.
- **Validation and removal** The native provider checks the dispatch and
  buffer contracts in both modes. Software WebGPU replay compares split and
  final output for SG16 with sparse and fully masked rows. Physical SG32
  and model-wide performance remain unverified. Remove when upstream reuses
  direct KV loads with equivalent layout and arithmetic.

## Vector Flash Attention with partial subgroups

- **Patch** `ggml-webgpu-vector-attention-partial-subgroup.patch` against llama.cpp
  b12973, after the two-head vector overlay. Applies in normal and GPU profile
  builds.
- **Scope and contract** Run the existing split algorithm with a contiguous run
  of actual lanes when the workgroup contains a partial subgroup. Keep the
  same dispatch, scratch, bindings, and uniforms for single- and two-head
  kernels. The reducer reads every split even when its subgroup cannot assign
  one lane to each split. A full workgroup subgroup passes constant lane geometry
  to the shared split implementation. The reducer keeps its subgroup arithmetic
  when coverage is known.
- **Validation and removal** Replay both kernels and the reducer against a
  single visible row with a known value, including a row in the last split.
  Compare a full SG16 configuration and a reported SG32 configuration with
  16 active lanes. Remove when upstream covers these partial configurations.

## Masked dot products in paired vector Flash Attention

- **Patch** `ggml-webgpu-vector-attention-masked-dot.patch` against llama.cpp
  b12973, after the vector partial-subgroup patch in normal and GPU profile
  builds.
- **Scope** The long single-query F16 KV head-pair path with a fixed SG16.
  The dot omission requires all 16 invocations in one subgroup, absolute
  query components bounded by `2^100`, positive scale at most one, and
  at least four mixed tiles in the current mask-state chunk. Check the query
  bounds once, when the workgroup first reaches such a chunk.
- **Contract** For an exact negative-infinity mask, inspect the packed half
  exponent bits for every key value in the four-lane stripe. If any value
  is nonfinite, all four lanes use the existing dot and reduction order.
  Keep the V pass, softmax, bindings, scratch and dispatch unchanged. A
  rejected optional pipeline uses the existing head-pair pipeline.
- **Validation and removal** Use the normal and profile provider tests for
  eligibility, fallback, bindings and dispatch. Software WebGPU replay
  covers finite and nonfinite keys, query limits, and interleaved KV strides.
  Remove when upstream handles masked scores with equivalent semantics.

## Masked dot products in fixed SG32 vector Flash Attention

- **Patch** `ggml-webgpu-vector-attention-partial-masked-dot.patch` against
  llama.cpp b12973, after the paired masked-dot patch in normal and GPU profile
  builds.
- **Scope** The same long single-query F16 KV path on a reported fixed SG32.
  Scan masked keys within the contiguous 16-lane query subgroup when the
  workgroup has two subgroups. The eight-head grouped path selected by the
  sparse-mask hint also scans masked keys within a full 32-lane subgroup.
  Other layouts use the ordinary dot arithmetic. Variable-width adapters
  remain outside the head-pair selection.
- **Contract** A stripe leader reads the exact mask value and shuffles it
  relative to the first selected lane. Preserve the query bound, dense mixed
  tile requirement, and entire stripe's dot for any nonfinite key component.
  Keep the late mask load, softmax, V pass, bindings and dispatch. A validation
  rejection uses the ordinary head-pair pipeline.
- **Validation and removal** Use the normal and profile provider tests for
  eligibility, fallback, bindings and dispatch. Software replay exercises two
  16-lane subgroups, nonfinite keys, and a partial KV tile. CPU enumeration
  checks four-lane coverage and the exponent test for the full 32-lane case.
  A physical full-subgroup run is needed to verify its output and timing.
  Remove when upstream handles these topologies with equivalent semantics.

## GPU Profile subgroup observations for grouped Flash Attention

- **Patches** `ggml-webgpu-qsa-t1-topology-template-profile.patch` and
  `ggml-webgpu-qsa-t1-topology-profile.patch` against llama.cpp `78ab1ed222`.
  The profile recipe applies the shader overlay before embedding and installs
  the capture after the other distribution collectors.
- **Scope** Sample one workgroup in one admitted eight-head, fixed SG32 QSA
  operation per graph. Check the adapter's storage and binding limits, the
  profile buffer alignment, and the capacity of the existing host readback.
  A pipeline rejection uses the ordinary grouped attention pipeline.
- **Contract** Copy aggregate subgroup data into the existing timestamp
  readback. Timeline queries retain their original buffer prefix. The sample
  describes the instrumented kernel's actual active lanes and entry branch.
  Keep the regular shader and the public ABI out of the profile patch.
- **Validation and removal** Check generated shaders, optional fallback,
  command order, and collector bounds in the native provider. Remove when
  the same GPU Profile information is available upstream or the observation
  is retired.

## Q4_K projections for four-token Qwen4 verification

- **Patches** `ggml-webgpu-qwen4-q4-verifier-template.patch` before shader
  embedding and `ggml-webgpu-qwen4-q4-verifier.patch` after the verification
  attention overlay. Both WebGPU profiles use the same projection shader.
- **Scope** The optimized Qwen4 graph marks its own Q4_K attention/recurrent
  output projections, combined recurrent QKVZ projection and PLE key/value
  projections in a single-sequence token verifier with four reserved output
  rows and at least three rollback slots. The backend accepts 4096×2048 on
  fixed SG32 and 2048×{2048,8192,12288} on fixed SG16 or SG32. It checks
  ordinary precision, physical storage bindings, and device limits. Other
  matmuls and MMVQ retain their existing selection.
- **Contract** Each column keeps the ordinary single-token dot and subgroup
  order, with the packed or scalar accumulator selected from the same key.
  The shader
  decodes a Q4_K block once for the four activation columns. Pipeline rejection
  selects the previous four-column path. A cold attempt refreshes the graph
  node and binding checks before recording any work. A change in eligibility
  rebuilds the graph so its projection markers match the current batch.
- **Validation and removal** Compare the exact projection to four sequential
  launches with real Q4_K rows and keep the negative dispatch tests for layout
  and optional-pipeline failure. Full-model verification also requires the
  preceding activations and cache state to agree. Remove when upstream provides the equivalent short-batch
  kernel and eligibility behavior.

## Shared-expert SwiGLU for four-token Qwen4 verification

The `ggml-webgpu-qwen4-shared-four-columns-*.patch` stages extend the existing
cooperative Q4_K gate/up fusion to a marked Qwen4 verification graph. The
K2048/M512 gate and up blocks are read once for four F32 activations. Each
column keeps the single-token lane order, the two subgroup reductions, and
the SwiGLU epilogue. A workgroup uses 16 KiB of shared partial results and
requires fixed SG16 or SG32. The variant uses the existing weight and
activation bindings without an extra device allocation.

The graph marker uses the same reuse condition as the verification
projections. The encoder requires the original cooperative single-token key
for both matmuls and rechecks layout, live readers, and bindings after
optional pipeline creation. Other graphs and devices use their existing
kernels. Compare with the original fused single-token shader, including
partial reported subgroups, and check the storage limit and cold fallback
with the native recorder. Remove the overlay when upstream provides this
verified cooperative projection.

## Shared-expert down projection for four-token Qwen4 verification

`ggml-webgpu-qwen4-shared-down-template.patch` adds the four-column
reduction before shader embedding. `ggml-webgpu-qwen4-shared-down-four-columns.patch`
marks the shared expert's K512/M2048 Q4_K or Q6_K projection in the existing
short verification graph. The optional pipeline keeps the selected single-token
WG32 block groups and both subgroup reductions. It stores the four columns in
2 KiB of shared partials and uses one workgroup barrier.

The marked projection requires fixed reported SG16 or SG32, the ordinary
quantized weight layout, F32 activations without explicit precision or scales,
and nonoverlapping bindings. Ordinary decode and prefill retain their existing
pipelines. The recorder checks the compiled source, dispatch, cache identity,
limits, and fallback after cold pipeline creation. Remove when upstream
provides equivalent verification and fallback behavior.

## Four-column BF16 projection on Apple WebGPU

`ggml-webgpu-bf16-t4-reduction.patch` reuses the four-column reduction for
the plain BF16 K2048/M12288 projection with four F32 inputs. It keeps the
legacy 256-invocation tile and the same arithmetic order. Each workgroup
reduces the four columns through 16 KiB of shared memory with one barrier.
This applies to ordinary and verification graphs with the same bindings.

Selection requires Apple fixed SG32, the original raw layout, default
precision, and checked nonoverlapping bindings. The existing projection
handles unsupported layouts and rejected optional pipelines. Revalidate
bindings after a cold pipeline creation wait. Full projection-bank
comparisons reproduced the same output and reduced time on Apple WebGPU.
Remove when upstream supplies an equivalent four-column BF16 kernel.

## HC down projection for four-token Qwen4 verification

`ggml-webgpu-qwen4-hc-down-four-columns-template.patch` and
`ggml-webgpu-qwen4-hc-down-four-columns.patch` extend the existing BF16
HC down/inject fusion to the marked four-token graph. On a fixed reported
SG32, each workgroup reads up to eight weight rows once for four input
columns, in the single-token lane and reduction order. The fusion writes
all 260 scaled rows per column, including the four inject rows, and writes
the 256 SiLU outputs in their separate packed range. It accepts the raw
and interleaved BF16 weight layouts.

The encoder requires the original four-node graph, with no additional raw
projection readers and with compatible bindings. After a pipeline creation
wait, it checks the graph and weight layout again. A rejected fusion uses
the existing projection and elementwise operations. The single-token
kernels and large prefill selection are unchanged. The native fixture covers
the dispatch, view stride, unmarked graph, unsupported subgroup, and layout
change during compilation. Remove when upstream can share these weight
reads and preserve both outputs with the same fallback.

## Attention input projections for four-token Qwen4 verification

`ggml-webgpu-qwen4-verification-attention-inputs.patch` applies the existing
four-column admission to the marked Q4_K query and Q4_K/Q6_K key and value
projections. K2048/M8192 shares the packed Q4_K single-token decoder across
columns. K2048/M512 keeps the WG128 single-token block assignment and reduces
the columns together using 8 KiB of workgroup memory. K2048/M12288 Q6_K shares
the existing packed-input accumulator for raw GGUF weights. Paired Q6_K keeps
its existing path, including when the graph marks it for verification.

The short verification graph, contiguous buffers, default precision, fixed
reported SG16 or SG32, and optional-pipeline fallback rules are the same as for
the other marked projections. Ordinary T1 and prefill admission is unchanged.
The native fixture exercises the new scratch limit and rejects a cold failed
pipeline. Remove the overlay when upstream preserves the single-token order
and layout across the four verification columns.

## Shared key and value loads for grouped vector Flash Attention

`ggml-webgpu-qwen4-verification-attention.patch` also admits four-query
attention when the existing ranked scorer identifies a short, single-sequence,
all-output verification batch with enough recurrent rollback. The graph passes
that marker through the ranked mask. The vector pipeline also requires a sparse
visibility bound and sufficient storage for eight query heads per workgroup.
Each query retains its own mask, split order, output and reducer. The ordinary
batch, unsupported device or layout, and scoped pipeline rejection use the
existing path. Remove the overlay when equivalent grouped verification is
available upstream. Compare the entire split scratch and final values as well
as the dispatch and binding contracts in both profiles.

- **Patch** `ggml-webgpu-vector-attention-grouped-heads.patch` against llama.cpp
  b12986. Applies after the paired masked-dot patches in normal and GPU profile
  builds. The paired path reloads each key and value for every two query heads.
- **Scope** The admitted 16-query-head, two-KV-head, D256 single-token vector
  path with F16 KV and fixed subgroup limits of 16 or 32. A positive
  visible-row upper bound up to 2,051 selects grouped loads below 16,384
  key rows when the ordinary vector encoder uses its full split count.
  With 256-row padding, that begins at 768 rows for subgroup width 16 and
  1,280 rows for width 32. At 16,384 rows and above, the visible-row limit
  is `keyRows / 8 + 3`. Use eight query heads with 18,576 bytes
  of workgroup storage, or four with 9,872 bytes. Below 16,384 key rows
  a failed grouped selection uses the generic vector pipeline. The long
  path retains the paired fallback.
- **Contract** The hint changes dispatch geometry only. Each head keeps its
  original reductions, nonfinite handling and scratch layout. The classifier,
  reducer and GPU buffers stay the same. Scoped creation may suspend, so the
  encoder checks the current operands and hint again afterwards.
- **Validation and removal** The provider test checks the two subgroup widths,
  storage limits, validation fallback and unchanged bindings. Software WebGPU
  replay compares split scratch and output bits. Measure the cold pipeline
  creation and steady decode separately on physical adapters. Remove this
  patch when upstream shares the loads with the same numerical contract.

`ggml-webgpu-qsa-two-key-rows-template.patch` changes the canonical shader
before embedding. `ggml-webgpu-qsa-two-key-rows.patch` connects the pipeline
after grouped attention and before the optional topology diagnostic. In the existing eight-head, fixed
SG32, single-token variant at 16,384 or more key rows, a stripe reuses a
workgroup Q packet across two keys. Each key keeps its own masked-dot
decision and ascending accumulation. Only complete tiles omit clearing
their score slots before all stripes overwrite them. The shared storage,
bindings and reducer are unchanged. A rejected variant returns to the
ordinary eight-head pipeline with a separate cache entry. Check the
threshold, rejection, and four-token path in both builds, and replay
the actual emitted split with unchanged classifier and reducer. Remove
the patch when upstream implements equivalent Q reuse.

### Skip masked vector work when the cache is known finite

- **Patches** `ggml-webgpu-qsa-finite-kv-template.patch`,
  `ggml-webgpu-qsa-finite-kv-eligibility.patch`, and
  `ggml-webgpu-qsa-finite-kv.patch` extend the same pinned WebGPU path.
- **Scope** Use the existing D256 grouped single-token pipeline with separate
  F16 K/V, fixed SG32, and 16,384 to 32,768 visible-addressable cache rows.
  Register single-sequence, unshared QSA storage after its first zero fill.
- **Ownership** Keep two sticky bits per registered layer in one GPU word.
  The checked SET_ROWS kernel classifies raw input bits before F16 conversion.
  Raw writes, external copies, and unknown overlapping dispatches invalidate the
  affected pair before their work is queued. Zero fill preserves the current
  bits. An in-context undo restores the same physical rows from their earlier
  snapshot, with the sticky bits retained. Checked allocation failure leaves
  the cache on its existing path.
- **Guarded capture** `ggml-webgpu-qwen4-capture-finite-kv.patch` checks
  the same dispatch permissions without updating live proofs during guarded
  recording. If an overlapping binding would invalidate a proof, the capture
  is declined before submission. Ordinary encoding still applies invalidation
  before the dispatch.
- **Execution** Reuse the mask classifier to choose one of two indirect work
  grids. With a sufficiently sparse mask and valid proofs, skip masked dot
  products and value reads only where the existing accumulation is preserved.
  Both split implementations use the same reduction. Use 24 additional bytes
  for the grids. The GPU Profile variant retains the first topology sample.
- **Validation and removal** Check the normal and profiled emitters, the
  tracked writer's finite and invalid-index cases, and foreign cache writes.
  Compare all scratch and output bits with the emitted fixed-width paths.
  Measure physical adapters independently. Remove the overlays when upstream
  provides the same validity boundaries and sparse execution.

The optional finite-mask reuse overlays target llama.cpp `78ab1ed22` in
both WebGPU modes. The template patch adds a lane-local mask to the selected
finite split. The host patch limits selection to fixed-SG32 Apple adapters,
the exact uploaded F32 scale `0.0625`, and a visible-row upper bound of 2,051.
The existing GPU chooser still directs dense cases to the ordinary split.
Incomplete subgroups keep the existing arithmetic and mask loads, the two
finite pipelines share their bindings and scratch, and rejected optional
creation retains the existing finite split. The topology diagnostic retains
its dedicated pipeline. The provider fixture checks selection, rejection,
binding identity and warm encoding. Remove the overlays when equivalent mask
reuse and fallback are available upstream.

## Wider tiles for long BF16 prefill projections

- **Patch** `ggml-webgpu-bf16-prefill-wide-columns.patch` against llama.cpp
  b12973. Applies in normal and GPU profile builds.
- **Scope** The existing packed BF16 K8192/M260 projection with F32 inputs
  and output, at 61 or 128 columns. Require 128 invocations on the X axis and
  24 KiB of workgroup storage. Other devices and shapes use their existing tile.
  The wide path covers exactly 64 complete K tiles, so it uses the full tile
  bound while retaining the existing checks on partial rows and columns.
- **Contract** Stage 128 K elements for 32 output rows and 64 columns in the
  existing packed register shader. Share the weights between both groups of
  columns. Retain BF16 storage, F16 staging, ascending K accumulation in F32,
  bounds handling, and the same bindings and uniform. No extra GPU buffers.
- **Validation and removal** The provider checks both geometries, cache keys,
  grid and resource boundaries. Software WebGPU compares isolated projections
  with original packed BF16 weights. Physical GPU and model-wide performance
  remain unverified. Remove when upstream selects an equivalent projection tile.

## Q8_0 matvec sigmoid gate

- **Patch** `ggml-webgpu-q8-sigmoid-mul.patch` against llama.cpp `c212d25ad`.
- **Scope** Fuse a dense K2304/M3072/N1 Q8_0 matvec, its F32 sigmoid, and
  multiplication by an independent contiguous F32 vector of length 3072.
  Require one batch and the ordinary Q8_0 pipeline with a fixed subgroup
  width of 16 or 32. Use the same accumulator and multiply in the existing
  operand order.
- **Contract** The current backend graph slice must contain all three nodes.
  Check direct and raw-view readers of the discarded tensors. Accept a raw
  contiguous view as the other MUL input. An exact physical alias between
  this input and the result uses a single binding and reads each element
  before writing it. Check the GPU buffer ownership, lengths, alignment,
  and binding limits. The Q4_K SwiGLU fusion shares these binding checks.
- **Integration** The normal and profiling providers specialize the same
  subgroup source. The two gate variants have separate pipeline cache keys.
  GGML layouts, model placement, and the public ABI are unchanged.
- **Validation and removal** Exercise both binding layouts, graph splits,
  additional raw-view readers, and varying subgroup widths through the
  complete provider. Replay the emitted shaders for both subgroup widths
  with packed Q8_0 inputs and compare the complete output against the three
  original dispatches. Keep the original dispatches for unsupported graphs
  or limits. Remove this patch when upstream supports an equivalent
  epilogue with the same lifetime, layout, and subgroup guarantees.

## Independent-subgroup indexed Q8_0 and Q5_K decode

- **Patch** `ggml-webgpu-indexed-q8-q5-subgroup.patch` against llama.cpp `c212d25ad`.
- **Scope** Extend the independent-subgroup indexed matvec to Q8_0 at K1152 or
  K2304 and Q5_K at K2304. Require M2304, eight selected experts, one input
  token, F32 activations and outputs, and logical subgroup width 16 or 32.
- **Contract** Use the existing quantization loaders, packed weight layout,
  and physical binding checks. Select the 128-wide workgroup only when it
  fits the X dimension. The independent shader writes the same output
  layout and zeroes skipped expert slots. F32 reduction order changes.
- **Validation and removal** Check selection and fallbacks in both providers.
  Replay the emitted kernels with bounded slices of representative GGUF
  weights and check every selected output against an independent reference,
  including duplicate and skipped experts. Other shapes and capabilities use
  the existing backend selection and cooperative dispatch when supported.
  Remove this patch when upstream supplies equivalent selection for these
  packed formats.

## Single-token WebGPU Q4_0 GEGLU

- **Patch** `ggml-webgpu-q4-geglu.patch` against llama.cpp `07ba74babd`.
- **Scope** Fuse two Q4_0 projections of one F32 input and their split
  GEGLU activation. Admit K1536/M6144 or M12288 and K2560/M10240 with the
  existing independent-subgroup matvec selector.
- **Contract** Retain separate cache entries for fixed widths 16 and 32
  and an optional requested width of 16. Preserve the regular kernels for
  unsupported resources, overlapping ranges, other readers, or pipeline
  rejection. Recheck ownership and mode after cold pipeline creation.
  Use original packed weights and write the final row directly. Bind each
  buffer with the same storage access mode when disjoint regions share a
  backing GPUBuffer.
- **Validation and removal** Compare emitted shaders with the three
  regular dispatches and exercise the native graph and pipeline lifecycle.
  The optional Dawn regression in `tests/runtimes/llama_cpp/webgpu-q4-geglu`
  submits the emitted shader with shared and separate buffers.
  Remove once upstream provides equivalent checked GEGLU fusion.

### Single-token WebGPU Q4_0 SwiGLU

- **Patch** `ggml-webgpu-q4-swiglu-fusion.patch` against llama.cpp
  `7dca4a8daa`. Apply after the existing Q4_0 fusion recipe.
- **Scope** Admit K2048/M7680 for split SwiGLU when both projections
  share a single F32 input and meet the existing graph, binding and
  independent-subgroup checks.
- **Contract** Use the ordinary SwiGLU expression and keep the same
  Q4_0 decoder, reduction, bindings and final output allocation. Include
  the activation in the pipeline key alongside fixed or requested width.
  The existing closure, replan, and optional rejection rules still apply.
- **Validation and removal** Exercise both activations and pipeline modes
  in the native graph tests. Compare the fused output and time with the
  three ordinary dispatches using the emitted shaders and synthetic data
  on software Vulkan. Native recording covers requested width 16.
  Physical-device and full-model throughput remain unmeasured.
  Remove when upstream provides equivalent checked SwiGLU fusion.
- **Alternative** Keep the two independent projections and the ordinary
  split SwiGLU dispatch.

## Single-output row selection in Gemma 4

- **Patch** `gemma4-single-output-row.patch` against llama.cpp `07ba74babd`.
- **Scope** Use the original row and attention masks directly when the
  graph has one input and one output. This removes identity gathers and
  the shared-KV output mask copies for the eligible graph.
- **Contract** Base the decision on the effective graph output count.
  Preserve the established topology for parallel pipelines, zero-output
  steps that still update KV, and batches with multiple rows.
- **Validation and removal** Compare real synthetic-model graphs and
  outputs across shared and independent KV, embeddings, graph reuse, and
  state restore. Remove when upstream skips the equivalent identity work.

## Gemma 4 per-layer projection for shared KV

- **Patch** `gemma4-shared-ple-projection.patch` against llama.cpp
  `7dca4a8daa`, after `gemma4-single-output-row.patch`.
- **Scope** Project the KV-writing layers for the full text batch. For the
  layers that reuse KV, project only the padded rows selected by the existing
  shared-KV pruning when those rows cover at most half the batch. The split
  uses contiguous, canonical F16 weights. Adapter weights, folded weights,
  explicit input or weight scales, embedding input, evaluation callbacks,
  training, and parallel pipelines use the full projection.
- **Contract** Reuse the original per-layer embedding lookup and scaling
  stage. Both weight ranges are views into the same weight tensor and retain
  the original precision policy. Each RMS normalization still covers one
  layer's embedding width. Preserve output selection, graph reuse, and all KV
  writes. Matrix dimensions can select different backend kernels and rounding.
- **Validation and removal** Compare logits and saved KV state with the full
  projection, including empty and sparse output, unequal output counts across
  sequences, and graph reuse. Check the selected projection shapes and fallback
  when no useful rows can be removed. Remove when upstream projects equivalent
  selected per-layer embeddings.

## Gemma 4 compact per-layer token lookup

- **Patch** `gemma4-compact-ple-lookup.patch` against llama.cpp `7dca4a8daa`,
  after `gemma4-shared-ple-projection.patch`.
- **Scope** When selecting shared-layer projection rows, use a canonical
  host-resident Q6_K token table whose layer boundary falls on a quantization
  block boundary. Decode one prefix row per input token and one suffix row
  per padded output position. Other tables and contexts keep the common lookup.
- **Contract** Both table views retain the original vocabulary row stride.
  Resolve the padded positions to token IDs on the CPU and keep the lookups
  on the CPU so the device receives compact F32 rows. Preserve the existing
  input prefetch, selection masks, and independent per-layer normalization.
  An output-free batch reads only the prefix. The table stays in its original
  allocation.
- **Validation and removal** Compare logits, KV state, and transferred bytes
  with the shared projection, including an unaligned layer boundary, empty
  output, distributed sequence padding, and repeated graph reuse. Remove when
  upstream limits host lookups for shared layers to the selected rows.

## Shared message bank for Inkling loop passes

- **Patch** `inkling-loop-shared-mix-state.patch` against llama.cpp `07ba74babd`.
- **Scope** Share the normalized state bank's final concatenation and
  contiguous transpose among the layers that read the same previous pass.
  Keep upstream's normalized stack reuse and each layer's own query, scores,
  softmax and weighted sum. The first pass has no previous bank.
- **Integration** Apply before the WebGPU row-view patch. The row-view layout,
  visit order and recurrent cache slots retain their existing definitions.
- **Validation and removal** Check logits and saved state with a loaded loop
  fixture across prefill and continued generation. Shared values are graph
  dependencies and can live until the last reader. Recheck peak allocation
  and transfer cost when changing the scheduler or model layout. Remove the
  patch when upstream shares the same bank.

## Final output selection for Inkling and Inkling Loop

- **Patch** `inkling-output-row-selection.patch` against llama.cpp `7dca4a8daa`.
  Apply after shared loop mix state and before the WebGPU packed row views.
- **Scope** For ordinary inference, skip the final mix, normalization and head
  when the batch requests zero outputs. For a nonempty selection of at most half
  the rows, gather the selected states before mixing and reuse existing shared
  block state. KV and recurrent updates still process every input row.
- **Coupling** Preserve full-token graph outputs when the context requests final
  layer features, embeddings, next-token state, training, evaluation callbacks,
  or pipeline parallel execution. Keep the selection tensor live through both
  gathers and use the actual depth bank shape when forming query batches.
- **Validation** The [native output fixture](../../../tests/runtimes/llama_cpp/inkling-output/README.md)
  compares synthetic Inkling2 and Inkling2 Loop logits and saved sequence state
  across mixed output counts, append and restore. Compare the representative
  WebGPU output subgraph against an independent reference. Its kernel timings
  cover the isolated graph on software WebGPU.
- **Removal** Remove when upstream avoids final mixing for unused output rows
  while retaining the same context and state contracts.

## Packed row views in the Inkling graph

- **Patch** `inkling-packed-row-views.patch` against llama.cpp `26d4e0308a`.
- **Scope** WebGPU preparations use scores on the left and the transposed
  bank on the right for the F32 matrix fallback at width 2304, depth 2–5,
  1–128 tokens and 1, 3 or 4 queries. Count tokens in the bank after
  output selection. Other shapes keep the upstream operands.
- **Contract** This order uses the F32 small-K matrix path even when the
  [depth blends](#depth-residual-mixing) cannot run. Four-query loop
  messages can share a transposed bank across layers. Keep that transpose
  and all matrix consumers when there is more than one reader. Reshape
  one query or transpose and pack multiple queries to restore the upstream
  layout. Keep the upstream row views and their token stride. Preserve the
  upstream `OUT_PROD` probe and path on supporting backends, including CPU
  and Wasm CPU.
- **Validation and removal** The native Inkling fixture checks operand
  order, output shape, row offsets, token stride, sparse selection and the
  placement probe. Both native providers check that an additional reader
  outside the current slice prevents fusion. Compare F32 outputs and time
  the full graph including packing and shared readers when revisiting the
  shape limits. Drop the override when upstream supports these blends or
  the matchers consume the upstream layout.

## WebGPU 1024-point Hadamard transform

- **Patch** `ggml-webgpu-fwht-1024.patch` against llama.cpp `c212d25ad`.
- **Follow-up** `ggml-webgpu-fwht-private-tail.patch` completes spans 128,
  256 and 512 in each lane's eight private values. It preserves the butterfly
  order, 128-lane workgroup and 4 KiB allocation and removes three barriers.
- **Scope** Use a butterfly transform for an explicitly Hadamard-hinted
  F32 matrix product with packed 1024-element columns, at least five columns,
  and default source and accumulator precision. Require 128 invocations and
  4 KiB of workgroup storage. Keep the ordinary matvec and subgroup-matrix
  routes for their existing inputs.
- **Contract** Preserve the register-tile path's half-precision input rounding
  and the normalized Sylvester coefficients. The F32 accumulation order
  changes. Each workgroup reads one input column and writes the matching output
  column. Accept contiguous input views and reject overlapping aligned storage
  ranges. The dispatch binds the input and output plus uniforms. The graph and
  loader retain the dense weights for fallback.
- **Validation and removal** Exercise the complete normal and profiling
  providers with contiguous views, shared buffers, explicit precision, and
  unsupported layouts and limits. Compare the emitted WGSL with the dense
  register-tile shader on representative decode and prefill shapes. Compare
  the private tail with the shared-memory transform on ordinary, offset-view
  and special-value inputs. Omitting both overlays uses the original matrix
  product. Remove them when upstream WebGPU accelerates the Hadamard hint with
  compatible layout and precision.

## WebGPU input multiply and Hadamard prefill

- **Patch** `ggml-webgpu-fwht-sign-prefill.patch` against llama.cpp `b12973`.
  Apply after the FWHT private tail and shared graph consumer guards.
- **Scope** A private packed F32 multiply, its zero-offset reshape and a
  Hadamard-hinted product for 5,120 input values and 90 or 128 tokens. The
  multiplier is a packed F32 vector repeated across tokens. Keep all other
  shapes, decode, explicit precision and subgroup-matrix routes unchanged.
- **Contract** Multiply in F32 before the existing F16 input rounding and
  normalized butterfly stages. Keep 128 invocations, 4 KiB shared storage,
  output order and graph allocation. Bind the original input, output and
  existing multiplier without an additional GPU buffer. Require disjoint
  aligned binding ranges. Preserve external readers and views of the dropped
  multiply and reshape, and private-source lifetime when the multiply reused
  its input storage. Recheck live graph edges and all bindings after optional
  pipeline creation yields. A validation rejection retains ordinary multiply
  and FWHT dispatches.
- **Validation** Check normal and profiling selection, source replacement,
  external readers, raw views, alias rejection, precision, capacity, warm
  reuse and recoverable pipeline rejection. Software WebGPU compares all
  output bits, NaN classifications, independent F64 samples, input and
  multiplier storage, and guards before and after mirrored timing. The
  measured prefill transform pair improves in both orders; physical adapters
  and model-wide first-token latency remain unmeasured.
- **Alternative and removal** Keep the separate multiply and existing FWHT.
  Remove when upstream combines the same preparation and transform while
  preserving precision, graph readers and fallback behavior.

## WebGPU packed F16 mask addition

- **Patch** `ggml-webgpu-add-cast-f16.patch` against llama.cpp `c212d25ad`.
- **Scope** In the existing WebGPU graph, combine F32 bias addition with its
  F16 cast. Accept a packed F32 mask or an immediately preceding private
  F16-to-F32 mask cast. Keep the ordinary operations for an unsupported layout,
  device limit, or graph slice.
- **Contract** Keep F32 addition and the native conversions used by ordinary
  WebGPU casts. Each invocation writes two F16 values as one output word. Use
  the shared raw-view index to preserve all readers of discarded values.
  Verify every aligned binding range and reject
  overlaps by physical buffer identity. Compatible disjoint ranges may share
  the same GPU buffer. GGML graph placement and allocations are unchanged.
- **Validation and removal** Exercise both routes, raw-view readers in a later
  graph slice, and overlapping storage in the normal and profiling providers.
  Replay the emitted original and fused shaders in the same arena with causal
  masks and rounding boundaries. Remove when upstream provides the equivalent
  packed fusion with the same lifetime and conversion guarantees.

## WebGPU indexed IQ4_NL paired half staging

- **Patch** `ggml-webgpu-indexed-iq4-paired-half.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Reuse the 128-row indexed IQ4_NL prefill tile with F32 input and
  complete K and M tiles. Use its existing K32 or K64 selection. Distinguish
  the paired stage in the matrix pipeline cache.
- **Contract** Read each packed word once and stage both sets of four
  coefficients. With an absolute scale from the smallest normal half through
  512, both the scale and the rounded products are normal finite half values.
  Multiplication in F32 is exact in that range, so half multiplication rounds
  the same exact product. Use the F32 product for other scales. Keep the
  shared storage, gather and binding layouts, and the ascending K order.
- **Validation and removal** Check emitted code and actual dispatch selection in
  both providers. Replay the shaders with synthetic packed weights, varied
  scales and routes, and independent reference samples. Remove the patch when
  upstream stages both nibbles with equivalent guarded arithmetic.

## WebGPU indexed NVFP4 half-vector staging

- **Patch** `ggml-webgpu-nvfp4-indexed-half-staging.patch` against llama.cpp `c212d25ad`.
- **Scope** In the grouped expert matrix shader, stage NVFP4 weights in
  half vectors when the activations and accumulator are F32. Retain the
  existing K and M tiles, bindings, shared storage, and F32 accumulation.
  Other input and precision combinations keep their existing staging.
- **Contract** Preserve every decoded half bit for all 256 scale bytes and
  16 codes, including signed zero and the exceptional scale byte 127.
  The normal and profiling builds use the same derived shader and
  pipeline key. Omitting this patch restores the scalar decode.
- **Validation and removal** Check indexed selection and fallbacks in both
  complete providers. Compare the emitted shaders and exhaustively check
  their scale and code combinations on a software adapter. Replay real
  expert gate and down weight slices against scalar staging and check all
  output bits. The replay measures kernel time on the software adapter.
  Remove this patch when upstream provides equivalent indexed staging.

The additional `ggml-webgpu-nvfp4-column-vectors.patch` uses four F32
accumulator lanes for adjacent input columns in the existing 128-row K32/K64
tile. Enable it for K2304/M2304, 128 experts, and top-eight broadcast-input
prefill at N128 with aligned activations and F32 accumulation.
Each lane keeps its ascending K order. Weight windows, workgroup memory,
dispatches, and buffer sizes are unchanged. The pipeline key separates this
layout from the ordinary scalar path. Check the emitted normal and profiling
shaders and compare whole output tiles on a software WebGPU adapter. Remove
when the upstream kernel provides an equivalent column layout.

## Compact relative-position bias for Inkling Flash Attention

- **Patches** `inkling-indexed-half-flash.patch`, `ggml-webgpu-indexed-half-flash.patch`,
  and `ggml-cpu-indexed-half-flash.patch` against llama.cpp `07ba74babd`.
- **Purpose** Keep Inkling's relative-position attention on WebGPU at large
  context and batch sizes without creating a dense per-head mask for prefill.
  Short queries still use the existing vector Flash path with a bounded F16
  mask generated into its scratch allocation.
- **Scope** The Inkling graph uses compact indexed bias for Flash Attention on
  the Wasm WebGPU backend with resident K/V and supported tensor layout. The
  upstream graph handles the automatic capability probe, disabled Flash
  Attention, observer and training modes, and unavailable device selection.
  An admitted WebGPU device that cannot handle the half-mask mode uses the
  dense F16 fallback. The WebGPU source applies in both normal and GPU-profile
  builds. Ordinary Flash also checks the actual aligned F16 mask binding
  against both device limits.
- **Contract** The indexed mode adds relative bias to the input mask in F32 and
  rounds the combined sum to F16 before the head slope. The GPU scalar shader,
  vector mask producer, and CPU fallback preserve this rounding. CPU-only
  builds keep upstream behavior. The setup adds no public ABI controls.
- **Upstream alternative** Use the upstream dense mask, or update to upstream
  relative-position Flash Attention that meets the same rounding, allocation,
  and vector-decode contracts. Upstream already passes the bias table and
  indices directly. Its indexed mode performs the addition in F32 without the
  F16 rounding step. Preserve the upstream mode for other callers and review
  mode tags, tensor alignment and scratch allocation when updating upstream.
- **Validation and removal** Check ordinary mask bindings before and after
  allocation, transferred CPU views, scalar and vector pipeline selection, and
  numerical parity across prefill and generation. Remove the patches and
  generated shader entry together when upstream covers these contracts.

## Fused relative-bias projection for decode

- **Patches** `ggml-webgpu-relative-bias.patch` and its normal and
  profile host adapters against llama.cpp `ee4671584c`.
- **Scope** On the scalar WebGPU register-tile path, fuse the F32
  K16 projection from 1,024 relative-position buckets and the following
  24-head sink subtraction. Read the original table and stage its appended
  row as zero. Keep the existing sink producer and graph order.
- **Contract** Check that the skipped PAD and projection are private to
  the fused operation. Check device ownership, binding limits and physical
  ranges, including live inputs that the delayed dispatch still needs.
  Preserve F16 staging and F32 accumulation and subtraction. Reuse the
  original GPU buffer and reserve no new graph storage. Unsupported
  layouts and recoverable pipeline rejection use the original operations.
- **Validation and removal** Exercise both host adapters, buffer reuse
  hazards, exposed intermediate outputs and optional pipeline rejection.
  Compare the emitted WGSL with the original sequence in a software
  WebGPU replay. Remove when upstream supplies an equivalent decode
  projection with checked lifetime and numerical behavior.

## Fused sigmoid, bias and expert sort for decode

- **Patch** `ggml-webgpu-router-sort.patch` against llama.cpp `ff37ac728e`.
  Applies to normal and GPU-profile builds.
- **Scope** Fuse F32 sigmoid, same-shape bias addition and descending argsort
  for a single token and 128 experts. The probability reshape for routing
  weights may appear between the sigmoid and bias addition.
- **Contract** Store the unbiased probabilities for their other graph
  consumers and sort all 128 indices with the original bitonic comparisons.
  Match the stock network size, including its padded stages. Check the
  skipped addition for raw views and external readers, including across
  an optional pipeline wait. Use the same live-reader check for the
  preceding relative-bias fusion. Accept separate
  probability storage or an exact in-place range, with checked non-overlap
  for the other bindings. Keep the original operations when the device
  limits, graph or pipeline do not admit fusion.
- **Validation and removal** Check both storage layouts, the two live outputs,
  external readers, aliasing and rejected pipelines. Check cold and warm
  fallback after an input edge changes during compilation. Compare the exact
  output indices and probability values with the ordinary sequence in
  software WebGPU. Remove when upstream provides equivalent fusion.

## Q4_K packed matvec for input and output projections

- **Patch** `ggml-webgpu-q4-k-packet-compact-output.patch` against llama.cpp
  `78ab1ed222`. Apply after the existing Q4_K packet matvec.
- **Scope** Admit K4096/M2048 unbatched Q4_K output projections for the
  independent subgroup matvec. Use its eight-row packed variant on fixed
  SG16 or SG32 with appropriately aligned F32 input. Reuse the eight-row
  variant for K2048/M8192 and K2048/M12288 input projections already admitted
  to the independent matvec.
- **Contract** Keep the original stored weights, buffers, and F32 I/O.
  The independent subgroup tree can round differently from the legacy
  workgroup reduction. The eight-row variant for the tall shapes keeps the
  existing subgroup reduction and F32 accumulation order. Keep existing
  layout, MMVQ, and subgroup guards.
- **Validation and removal** Compare the production dispatch, alignment and
  unhandled cases, and check real Q4_K weights against independent F64
  reference. Remove when upstream provides equivalent matvec selection.

## Complete Q4_K rows in the single-column packet matvec

- **Patch** `ggml-webgpu-q4-k-full-rows.patch` against llama.cpp
  `79513e8fbb`, following the packed input and output projections.
- **Scope** On Apple GPUs with fixed 32-lane subgroups, the original
  128-thread workgroup owns 32 full rows. The two-row projection patch
  above uses four full rows where its grid fits. Skip the row check for
  K2048/M8192, K2048/M12288 and K4096/M2048 when the dispatch fits one
  grid row. For the latter two, read the existing 144-byte block as a
  structure and specialize the four or eight steps of each 16-lane group.
- **Contract** Keep the existing aligned F32 input, unbatched layout,
  subgroup, epilogue, overlap and MMVQ guards. Preserve the input, output
  and weight offsets, per-lane F32 operation order, subgroup reduction
  and partial-subgroup handling. Each layout is a separate pipeline key.
  The ordinary packet matvec remains the fallback. The upstream API
  provides no per-shape control for this data access pattern.
- **Validation and removal** Check the production dispatch, cache reuse,
  shape and grid limits, and other vendors and widths in the native
  provider. Compare emitted shaders on real Q4_K tensors. Isolated
  shader results do not establish model throughput. Remove the extension
  when the standard packet path is competitive on these projections.

## Fused BF16 HC gates and stream mixing for short batches

- **Patch** `ggml-webgpu-hc-pre-mix-short-batch.patch` against llama.cpp
  `78ab1ed222`. Apply after the single-token HC gate and stream mix.
- **Scope** Admit two to four columns of the contiguous BF16 K256/M8192
  projection, reshape and stream mix on fixed logical subgroup width 32.
- **Contract** Reuse each packed weight load across columns. Keep the
  paired single-column F32 reductions and mix order with independent
  per-column outputs. Require disjoint bindings and recheck both weight
  format and column count after optional pipeline creation. The graph
  retains the same allocation and placement. Reject other shapes and
  layouts through the existing optional fusion checks.
- **Validation and removal** Check per-column addressing, both WebGPU modes,
  and selected dispatches in the real model graph. Compare the emitted
  shader against the single-token fused path and the existing batched
  projection and mix. Remove with the upstream-equivalent HC optimization.

## Fused softmax and expert sort for decode

- **Patch** `ggml-webgpu-router-softmax-sort.patch` against llama.cpp `78ab1ed222`.
  Applies to normal and GPU-profile builds after the shared argsort changes.
- **Scope** Fuse one in-place F32 softmax over 256 values and its full
  descending argsort when the original softmax uses 1,024 lanes. A
  metadata-only probability reshape may occur between the two operations.
- **Contract** Reproduce the original softmax tree and keep all probabilities
  and IDs in their original ranges. Sort rounded probabilities with the
  existing compare order. Omit padded comparisons only when the normalization
  sum proves all probabilities are finite. Check buffer ranges and revalidate
  graph edges after the optional pipeline wait. Other layouts and rejected
  pipelines use the ordinary operations.
- **Validation and removal** Cover the two graph outputs, the reshape, and
  fallbacks for layout, device limits, and optional compilation. Compare the
  emitted shader with the ordinary softmax and sort, including tied and
  non-finite inputs. Remove when upstream provides equivalent fusion.

## Packed positions for relative attention prefill

- **Patches** `ggml-webgpu-indexed-relative-positions.patch` and
  `inkling-packed-relative-positions.patch` against llama.cpp `07ba74babd`.
- **Scope** Single-stream WebGPU Inkling graphs with at least two queries,
  resident K/V and an admitted rounded indexed Flash Attention operation.
  Smaller prefill tails use the same layout through the existing vector
  mask producer. Single-token decode and rejected graph candidates keep
  the existing distance-ID or dense-mask paths.
- **Contract** The internal Flash mode accepts one I32 tensor containing KV
  cell positions followed by query positions. Empty or future keys and
  distances at least as large as the extent use the last bias bucket.
  Reserve positions for the KV capacity and maximum microbatch, and
  upload only its active prefix.
  Scalar Flash, the vector producer and the CPU fallback retain the
  F16 rounding before the head slope. The shader cache separates this
  layout from precomputed IDs. Binding count, public API and model formats
  are unchanged.
- **Validation and removal** Verify the exact input range, both prefill
  pipelines, fallback, and transitions to single-token decode. Check the
  actual graph reservation and allocation in the Wasm runtime. Return to
  precomputed IDs as the upstream alternative. Remove both patches and
  their recipe entries when upstream supports an equivalent position input
  with bounded allocation.

### Query reuse in compact Flash Attention

- **Patch** `ggml-webgpu-flash-attn-reuse-q.patch` against llama.cpp
  `7dca4a8daa`. Apply after the compact position and scalar Flash tile overlays.
- **Scope** Packed-position scalar attention with the existing masked-tile
  skip, D128 K/Q and V, fixed subgroup width 16, WG128 and a selected
  64-row KV tile. The shader checks for a complete tile and 16 active lanes.
- **Contract** Read each query chunk once for four independent scores while
  retaining each score's accumulation order. Keep the same masking, softmax,
  workgroup storage, dispatch, bindings and uniforms. The cached variant
  includes a separate key flag. Incomplete tiles and other widths use the
  ordinary score loop.
- **Validation and removal** Exercise cache selection and nonmatching
  shapes in both provider modes. Compare the emitted shader on software
  Vulkan for windowed, dense and partial attention. Physical-device and
  full-model timing remain unmeasured. Remove when upstream provides
  equivalent query reuse. The unpatched recipe keeps the ordinary score loop.

### Shared K/V staging for grouped-query Flash Attention

- **Patch** `ggml-webgpu-flash-attn-gqa.patch` against llama.cpp
  `7dca4a8daa`. Apply after the scalar Flash tile and checked tensor binding
  overlays.
- **Scope** Scalar F32-query/F16-KV attention with D256, 128 queries, 24
  query heads, two KV heads and 256 to 1280 active keys in multiples of 256
  in one stream. Lengths of 768 and above use mask skipping and require
  32 KiB of workgroup storage.
  At 256 and 512 keys, retain the paired shader's 23 rows only for
  workgroup storage limits of 32,512 through 33,567 bytes. These limits
  preserve the previous admission range independently of the upstream
  scalar tile size. At longer lengths use 46 rows when the corresponding
  scalar kernel uses 54.
  Require an ordinary F16 mask, fixed advertised subgroup width 16, and checked
  disjoint binding ranges, including key-major KV cache views.
- **Contract** Stage each K/V tile once per pair of query heads. The two
  heads keep separate scores, softmax and output. This reduces the grid from
  768 to 384 workgroups without adding GPU buffers or changing the parameter
  layout. The shader checks the actual subgroup geometry and uses an
  equivalent workgroup-wide path when eight full 16-lane groups are absent.
  Other layouts and recoverable pipeline rejection use ordinary Flash
  Attention.
- **Validation and removal** Exercise selection, permuted cache views,
  physical aliases and rejection in both provider modes. Replay the same
  geometry with nonzero binding offsets and validate every output on software
  Vulkan. Remove the overlay and its generated shader registration when
  upstream provides equivalent grouped-query staging.

## Affine RMS normalization with broadcast weights

- **Patch** `ggml-webgpu-rms-scale-mul.patch` against llama.cpp `07ba74babd`.
- **Scope** Fuse consecutive F32 RMS normalization, SCALE and broadcast
  row multiplication in ordinary WebGPU graphs. Preserve the original
  reduction variant, float operation order and the individual graph path
  when layout or lifetime checks fail.
- **Contract** Use the existing row geometry and guard physical bind ranges,
  output aliasing, intermediate readers and adapter limits. Read and store
  through compatible storage usages when multiple disjoint ranges share
  one backing buffer. Keep pipeline creation scoped and use the existing
  fallback on a recoverable optional-pipeline failure.
- **Validation and removal** Exercise the real native provider in both modes,
  aliasing and failure fallback, and compare emitted shaders with the two
  ordinary dispatches. This applies to Gemma router input and any equivalent
  shape. Replace the patch and associated tests when upstream provides the
  same fusion and numerical contract.

## Weighted RMS normalization with a residual

- **Patch** `ggml-webgpu-rms-mul-add.patch`, tested with llama.cpp `7dca4a8daa`.
- **Scope** Fuse weighted F32 RMS normalization with the adjacent residual
  addition for row widths 1536, 2048, 2560, 2816 and 6656, including LFM, Gemma
  and Muse shapes. The RMS, scale, and residual addition keep their order.
  A different workgroup width can change the F32 reduction rounding.
- **Contract** Guard the graph consumers and allocations, and allow
  disjoint bindings in a shared storage buffer. Preserve the individual
  dispatches for unsupported shapes, unsafe aliases or recoverable
  pipeline creation failures.
- **Validation and removal** Check selection and lifetime in both native
  providers and compare the emitted shaders against separate dispatches.
  Software WebGPU replay compared width 2048 at one, 112, and 128 rows.
  Retire the patch and tests when upstream implements the same fusion.

## Weighted RMS normalization with a sigmoid gate

- **Patch** `ggml-webgpu-rms-sigmoid-gate.patch` against llama.cpp `78ab1ed`.
  Fuse weighted RMS normalization, sigmoid and the final multiply for packed
  width-128 F32 rows in a single short slice. This includes the recurrent
  attention output of Qwen4. One workgroup per row keeps the existing F32
  reduction order for the 128 populated lanes and drops the all-zero lanes.
- **Contract** Require a private normalization and sigmoid chain with disjoint
  checked spans for all live bindings. Disjoint ranges of one GPUBuffer use
  the same `read_write` storage mode throughout the dispatch. Gate input views may
  occur between the weighted normalization and sigmoid. Existing dispatches
  handle larger or strided layouts, observed intermediates, unsafe placements
  and recoverable pipeline creation failures. Recheck admission after a cold
  pipeline attempt can suspend.
- **Command batching** Reserve enough parameter slots to encode the complete
  ranked QSA classifier and its indirect stages even when an earlier fusion
  moves that operation to the end of a command batch.
- **Validation and removal** Check the regular and profiling provider graphs,
  alias handling and optional pipeline fallback. Compare the emitted shader
  with the ordinary three dispatches. Retire this overlay when upstream has
  equivalent fusion. Keep the parameter-slot reserve for any retained
  classified QSA path.

## WebGPU dispatch binding cache and small batches

- **Patch** `ggml-webgpu-borrowed-dispatch-bindings.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Compare the ordered storage bindings and transient uniform
  binding by reference for warm cache requests. Keep up to two dispatch
  groups and uniform offsets on the stack.
- **Contract** The owner of cached keys, retained buffers and created bind
  groups remains the cache. Form contiguous descriptor entries during
  creation, including uncached oversized and non-buffer groups. Preserve
  arena bounds, planned offsets, invalidation generation and the profiled
  and ordinary submission order.
- **Validation and removal** Native host-encode tests bound temporary
  allocations for warm and oversized requests. Check the full contract
  suites and device error handling, and remove this patch when upstream
  has equivalent cache and small-batch encoding behavior.

## Large Q5_K vocabulary projection

- **Patch** `ggml-webgpu-q5-iq4-xs-projection-subgroups.patch` against
  llama.cpp `79513e8f` combines the Q5_K and IQ4_XS shape checks introduced
  on `07ba74babd`. The vocabulary condition applies only to Q5_K.
- **Scope** Contiguous Q5_K × F32 → F32 single-token projection with
  K6656/M202048 or K2304/M201024 and a fixed 16- or 32-lane subgroup. Reuse the existing
  independent subgroup shader family and exclude source overlap, integer
  activation quantization, epilogues and batched operands.
- **Contract** Preserve the weight format, bindings and allocation. The
  subgroup reduction can change the order of floating-point additions.
  Devices that cannot bind the original weights retain their placement
  and dispatch fallback.
- **Validation and removal** Exercise both subgroup widths and dimension
  boundaries in the native provider. Compare numerical error and time
  against the ordinary workgroup kernel. Remove when upstream provides an
  equivalent selection.

## Packed shared loads in indexed IQ3 prefill

- **Patch** `ggml-webgpu-indexed-iq3-k-vec4.patch` against llama.cpp
  `07ba74babd`.
- **Scope** Use four consecutive half values per workgroup load in the
  existing K32, 128-row indexed IQ3_XXS and IQ3_S kernels.
- **Contract** Preserve packed weights, the half accumulator and its K
  order, activation conversion, routing, and the shared storage budget.
  Activate the same kernel for direct and indirect dispatch. Keep the
  scalar path for the other tile layouts.
- **Validation and removal** Check the actual provider at the shared
  memory boundary and compare the emitted kernels against scalar staging.
  Remove when upstream supplies an equivalent workgroup layout.

## Packed shared loads in indexed IQ4_NL prefill

- **Patch** `ggml-webgpu-indexed-iq4-k-vec4.patch` against llama.cpp
  `07ba74babd`, after the indexed IQ3 packed shared loads.
- **Scope** Extend packing across K to the existing paired-half IQ4_NL K32,
  128-row kernel when complete tiles permit aligned vector activation loads.
- **Contract** Reuse the IQ3 workgroup layout and ordered half accumulator.
  Preserve scale conversion, the existing weight windows and zero padding.
- **Validation and removal** Check the aligned and scalar paths in the
  native provider and compare the emitted split-binding kernels. Remove
  when upstream provides the same workgroup layout.

## Ordinary Q5_K single-token projections

- **Patch** `ggml-webgpu-q5-iq4-xs-projection-subgroups.patch` against
  llama.cpp `79513e8f`, shared with the Q5_K vocabulary selector.
- **Scope** Apply the same independent fixed 16-/32-lane subgroup kernel
  to K2304/M1024, K2304/M3072 and K3072/M2304.
- **Contract** Keep the Q5_K decoder, tensor layout, bindings and buffer
  allocations. The order of F32 additions can change. Batched, overlapping,
  activation-quantized and incompatible subgroup configurations retain their
  existing paths.
- **Validation and removal** Verify actual dispatch, cache and fallback
  selection and compare emitted shaders with an independent scalar reference.
  Remove when upstream supplies equivalent selection.

## Ordinary IQ4_XS single-token projections

- **Patch** `ggml-webgpu-q5-iq4-xs-projection-subgroups.patch` against
  llama.cpp `79513e8f`, shared with the ordinary Q5_K selector.
- **Scope** Share fixed 16-/32-lane subgroup selection for the same three
  ordinary shapes with IQ4_XS. Keep large vocabulary selection specific to Q5_K.
- **Contract** Use the same IQ4_XS decoder and bindings with no extra GPU
  buffers. Reassociation can change F32 rounding. Preserve existing fallback
  for other layouts, subgroup sizes and activation-quantized kernels.
- **Validation and removal** Check cache and dispatch selection for both
  formats, including vocabulary fallback for IQ4_XS. Compare emitted results
  to GGML CPU dequantization and a double-precision dot product. Remove when
  upstream supplies equivalent selection.

## Grammar candidate UTF-8 staging

- **Patch** `llama-grammar-candidate-staging.patch` against llama.cpp
  `07ba74babd`. Applies during source preparation for CPU and WebGPU runtimes.
- **Scope** Append candidate codepoints to one temporary vector. Resolve
  candidate pointers after the final append. Reject ASCII starts that miss
  every active character rule before decoding the rest of those pieces.
- **Contract** Preserve candidate order, logit masks and grammar state.
  Keep the complete matching path for partial UTF-8 and stacks with token
  rules. The temporary buffers belong to one apply call. EOG and lazy trigger
  handling follow the existing paths.
- **Validation and removal** Compare the full masks on real vocabularies in
  host and Wasm runs, including partial UTF-8, EOG and lazy grammar states.
  Remove when upstream provides equivalent staging and filtering.

## Packed short dense prefill

- **Patch** `ggml-webgpu-dense-short-prefill.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** Use two columns per lane for short, aligned F32 and BF16
  projections with the covered K/M shapes. Use 6 KiB of workgroup storage
  and the existing K64 loop.
- **Contract** Preserve FP16 staging, F32 accumulation order and storage
  bindings. Check full K tiles, vec4 row and buffer alignment, separate
  input bindings and single-batch layout before selecting the tile. Pad
  partial workgroup rows and columns with zeros before reading a binding.
- **Validation and removal** Exercise both kernel geometries in the same
  pipeline cache. Check partial row and column tiles, device storage limits,
  alignment fallback and small inputs. Remove when upstream supplies an
  equivalent short-input path.

## Packed BF16 down projection for short prefill

- `ggml-webgpu-bf16-short-prefill.patch` extends the packed dense selector at
  `7dca4a8daa` in normal and GPU profile builds. The BF16 K10240/M320
  projection uses eight columns per workgroup at N5–8 and sixteen at
  N9–16. Both variants retain 32 rows, 64 invocations and the K64 loop.
- The two widths require 5,120 and 6,144 bytes of workgroup storage.
  Single-batch layout, F32 inputs and output, vec4 alignment and separate
  weight and activation bindings are required. The existing shader keeps
  half staging and F32 accumulation in K order, and guards partial tile
  loads and stores. There are no additional GPU buffers.
- The native provider checks both widths and their cache identities,
  resource thresholds, fallback, and dispatch. The emitted shaders are
  compared against an independent CPU dot product and timed with Dawn
  and llvmpipe. Remove the selector when upstream covers this layout.

## Wide Q6_K prefill with paired shared loads

- **Patch** `ggml-webgpu-dense-q6-wide-n64.patch` against llama.cpp b12973, in normal
  and GPU profile WebGPU builds.
- **Scope** Use a 64-row, 64-column tile for contiguous, single-matrix
  Q6_K K2048/M12288 and K6144/M2560 projections at N128, with F32
  activation and output.
  The ordinary 32-column tile remains available. The provider requires
  default precision, no external scales or overlapping bindings,
  128 workgroup invocations on the X axis, and 8 KiB of workgroup storage.
- **Contract** Stage packed weights once across 64 columns, retaining half
  staging and F32 accumulation in K order. Reuse the original three storage
  bindings and uniform. This tile belongs to the paired-half register path.
- **Validation and removal** The native provider checks the cache entry,
  workgroup geometry, binding sizes and offsets, and fallback boundaries.
  Software WebGPU replay checks full output bits and an independent dot
  product with packed GGUF weights. Physical-device timing is unverified.
  Remove when upstream selects an equivalent tile for this layout.

## Full-column tile for wide Q4_K and Q6_K prefill projections

- **Patch** `ggml-webgpu-dense-qk-projection-n128.patch` against llama.cpp
  b12973, in normal and GPU profile WebGPU builds. It extends the paired-half
  tile selection after `ggml-webgpu-dense-q6-wide-n64.patch`.
- **Scope** Contiguous single-matrix K2048/M12288/N128 projections with
  Q4_K or Q6_K weights, F32 activations and output, default precision, and
  separate binding ranges. The device needs 256 workgroup invocations on the
  X axis and 12 KiB of workgroup storage. The narrower tiles remain available.
- **Contract** Share one packed weight panel across all 128 columns. The
  existing shader retains scalar global loads, half staging, the same
  8-by-4 outputs per invocation, and F32 accumulation in K order. The
  three storage bindings, binding-relative offsets, and uniform are unchanged.
- **Validation and removal** The native provider checks cache reuse, dispatch,
  layout, and fallback at the resource boundaries. Software WebGPU replay
  with packed GGUF weights checks every output against the narrower tile and
  samples an independent dot product. Physical-device timing is unverified.
  Remove when upstream selects an equivalent tile for this layout.

## Short Q6_K prefill with paired shared loads

- **Patch** `ggml-webgpu-q6-short-prefill.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** For 5–31 input columns, permit the existing paired 64-row tile
  on single-batch Q6_K projections with K at least 1024, complete Q6_K
  blocks, and at least eight complete row groups.
- **Contract** Keep F32 inputs and output, half staging and F32 accumulation
  in K order. Require separated input bindings, default precision, 64
  invocations and 6 KiB of workgroup storage. Reuse the partial-column
  loader to zero invalid columns before accessing input.
- **Validation and removal** Check the boundary of the short tile and its
  cache entry in both builds. Compare generated kernels for short prompts
  against an independent Q6_K decode and dot product. Remove when upstream
  supplies equivalent short-input selection.

## Storage binding windows for IQ2 expert banks

- **Patch** `ggml-webgpu-indexed-iq2-weight-windows.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** Reuse weight windows for K2304 × M2304 × E128 banks in IQ2_XXS,
  IQ2_XS and IQ2_S when a single storage binding cannot address the bank.
- **Contract** Bind aligned, disjoint expert ranges of the same buffer.
  Preserve precision and the checked loader, allocation, buffer and binding
  limits. Use the existing placement recovery when the bank cannot be kept
  on the GPU.
- **Validation and removal** Check loader probes, ownership, size limits,
  and encoded decode and prefill bindings. Replay each format across the
  split boundaries with independent dequantization. Remove when upstream
  supports equivalent binding windows for these banks.

## Direct row decoding for one or two IQ3 expert columns

- **Patch** `ggml-webgpu-iq3-sparse-column-prefill.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** For 2–32 input tokens using the existing K32, 128-row IQ3_S
  or IQ3_XXS tile, use a row-local dot product for one or two active
  expert columns. Decode each row once for the pair. Use the existing
  staged tile for other counts.
- **Contract** Share the decoder between both paths, preserving F16
  rounding and K accumulation order. Load the column count uniformly
  before returning from the workgroup and account for its 16-byte shared
  allocation. Keep the existing buffers, gather and dispatch.
- **Validation and removal** Compare mixed column counts in one dispatch against
  the existing shaders and independent CPU dequantization. Check the
  storage limit, cache entries and both direct and indirect dispatch.
  Remove when upstream implements equivalent sparse expert tiles.

## Packed K64 tiles for full BF16 projection batches

- **Patch** `ggml-webgpu-bf16-wide-prefill.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** Reuse the existing packed half tile for BF16 weights with K2304,
  M384 and 64 or 128 input columns. The two-column short prefill retains its
  existing selection.
- **Contract** Keep the alignment, non-overlap, single-batch, F32 activation
  and output, and 8 KiB workgroup storage requirements. Buffer ownership,
  dispatch geometry, and BF16 conversion are unchanged.
- **Validation and removal** Check shape and storage boundaries in the provider
  tests. Compare outputs and timing against the scalar kernel with the emitted
  WGSL. Remove when upstream selects an equivalent tile for these shapes.

## Packed K64 tiles for narrow BF16 projection batches

- **Patch** `ggml-webgpu-bf16-small-row-prefill.patch` against llama.cpp
  `07ba74babd`. Applies after the packed BF16 tile extensions, to normal and
  profile WebGPU builds.
- **Scope** Reuse the existing packed K64 tile for BF16 K2304/M24 or M32 with
  exactly 128 F32 input columns and F32 output. The existing aligned,
  single-batch, non-overlapping, non-matrix-subgroup admission remains shared.
  It uses 64 invocations, four workgroups and 8 KiB of workgroup storage,
  compared with the scalar tile's 1 KiB. No subgroup feature or extra buffer
  is required. Other column counts retain their previous selection.
- **Contract** Preserve packed weights, F16 staging and ascending K F32
  accumulation. M24 uses the existing early input-row guard before reading
  inactive rows; the output row guard excludes those rows from stores.
  Bindings and the 16-word uniform remain unchanged, including aligned
  offsets and padded input-row strides.
- **Alternative and coupling** Keep the scalar tile if the additional shared
  storage is unavailable. This changes only shape admission and the existing
  guarded-edge key. Recheck tile geometry, loader guards and accumulation
  order when updating upstream.
- **Validation and removal** Provider tests cover shape, storage, alignment,
  batch, overlap and subgroup-matrix fallbacks. Emitted A/B shaders with real
  BF16 projection weights match all output bits, input bytes and canaries in
  software Vulkan replay; physical GPU and model-wide latency are separate
  measurements. Remove when upstream supplies equivalent checked tiling.

## Output-row vectors for IQ2 expert prefills

- **Patch** `ggml-webgpu-iq2-prefill-row-vectors.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** Use row vectors for IQ2_XXS, IQ2_XS and IQ2_S when the existing
  128-row K32 expert tile is available and the prefill batch has 64–128 tokens.
- **Contract** Each vector lane accumulates one output row in ascending K order.
  Reuse the same workgroup storage, activation and weight bindings, dispatch
  geometry, bit decoding and F16 rounding. Keep separate cached pipelines for
  the scalar and vector accumulators.
- **Validation and removal** Check token and storage thresholds, dispatch and
  split bindings with the native provider, and replay the emitted WGSL against
  independent dequantization. Remove when upstream has equivalent IQ2 tiles.

## Output-row vectors for short IQ2_S prefills

- **Patch** `ggml-webgpu-iq2-s-short-prefill-row-vectors.patch` against llama.cpp
  `ee4671584c`. Applies to normal and profile WebGPU builds.
- **Scope** Extend row vectors to 14–32 tokens for K2304 × M2304 × E128 IQ2_S
  banks using the existing K32, 128-row expert tile.
- **Contract** Reuse the shader, pipeline identity, F16 rounding, gather,
  dispatch and binding spans from the long-input row-vector path. Retain
  existing format, layout, alignment, precision and resource checks.
- **Validation and removal** Exercise the short-token boundaries and
  existing long-token threshold in the native provider. Compare the emitted
  shaders from the two-binding path using mixed and concentrated routes.
  Remove when upstream provides equivalent short expert tiles.

## Split bindings for IQ3 expert banks

- **Patch** `ggml-webgpu-indexed-iq3-weight-windows.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** Admit K2304 × M2304 × E128 IQ3_XXS and IQ3_S weights to the
  existing indexed loader and encoder for two or three storage bindings.
- **Contract** Bind contiguous ranges of one GPUBuffer at aligned expert
  boundaries. Retain allocation, ownership and operator checks, the
  device's whole-buffer limit, and the current single-binding route.
- **Validation and removal** Check placement and both dispatch routes across
  binding limits. Replay both decode kernels and direct and staged prefill
  across every boundary with independent dequantization. Remove when upstream
  supports equivalent binding windows for these banks.

## Split bindings for IQ1_M expert banks

- **Patch** `ggml-webgpu-indexed-iq1-m-weight-windows.patch` against llama.cpp
  `ee4671584c`. Applies to normal and profile WebGPU builds.
- **Scope** Admit K2304 × M2304 × E128 IQ1_M weights to the existing
  two- and three-binding indexed paths. The 141.75 MiB bank fits in two
  bindings at a 128 MiB per-binding limit.
- **Contract** Reuse the aligned word loader and disjoint ranges of one
  GPUBuffer. The entire bank must fit the buffer limit. Keep the existing
  ownership, resource and precision checks and the single-binding route.
- **Validation and removal** Check placement, dispatch and binding boundaries
  for decode and prefill. Compare the generated kernels across each boundary
  with independent dequantization. Remove when upstream admits these banks to
  equivalent binding windows.

## Output-row vectors for full IQ3 expert prefill batches

- **Patch** `ggml-webgpu-iq3-prefill-row-vectors.patch` against llama.cpp
  `07ba74babd`. Applies to normal and profile WebGPU builds.
- **Scope** Reuse the existing four-row IQ2 accumulation layout for IQ3_XXS
  and IQ3_S when the K32, 128-row tile is available for a 128-token batch.
- **Contract** Reuse the same buffers, shared storage, decoding, and dispatch
  geometry. Retain ascending K order in each F16 accumulator. IQ3_S keeps
  one active column per lane in sparse expert tiles.
- **Validation and removal** Check the 127/128-token transition, short-prefill
  selection, and split bindings. Compare the emitted shaders using mixed
  expert column counts and independent dequantization. Remove when upstream
  has equivalent IQ3 tiles.

## Dense IQ4_XS prefill with four-value shared staging

- **Patch** `ggml-webgpu-iq4-xs-prefill-k4.patch` against llama.cpp
  `7dca4a8daa`. Both WebGPU recipes apply it after the quantized shared
  staging overlays.
- **Scope** Select 64-row by 32-column tiles for ordinary IQ4_XS × F32 to
  F32 `MUL_MAT` at K2304/M3072/N128. Require contiguous singleton-batch
  tensors, disjoint bindings, default precision, the register-tiled
  path, 64 invocations in X, and 6 KiB of workgroup storage.
- **Contract** Store four decoded F16 weights per shared-memory entry and
  reuse the activation tile across 64 rows. Preserve the sixteen parameter
  words, binding spans, and ascending K order of the F32 accumulation.
  Cache this IQ4_XS shared mode separately from other paired quantized
  modes. The dispatch uses the existing tensor buffers.
- **Validation and removal** Exercise exact dispatch and adjacent fallback
  boundaries in the native recorder. Compare complete output buffers in
  software WebGPU with dense and sparse input. Physical-device and
  full-model performance require separate measurement. Remove when upstream
  provides an equivalent shared tile for the same layout.

## Attention mask row reuse on the host

- **Patch** `llama-kv-mask-decode-reuse.patch` against llama.cpp `7dca4a8daa`.
- **Scope** Single-query streams and ALiBi masks skip constructing the map and
  column lists used to reuse mask rows. Multiple queries in the same stream
  without ALiBi keep the existing reuse path. KV storage and mask values are unchanged.
- **Validation** Compare F16 and F32 masks against a scalar reference and check
  heap allocations for single-query and ALiBi cases. Cover sliding windows,
  indexed columns, spatial positions, and an independent first row per sequence.
- **Removal** Drop this overlay when upstream avoids bookkeeping where no query
  can reuse it.

## Dense causal decode masks from KV cell membership

- **Patch** `llama-kv-causal-decode-bitmap.patch` against llama.cpp
  `7dca4a8daa`, after `llama-kv-mask-decode-reuse.patch`.
- **Scope** Build the F16 or F32 mask for a single query in a single stream
  over dense columns of at least 64 cells. Cover causal position bounds and
  the standard sliding window. Indexed columns, spatial positions, ALiBi,
  and other window modes use the general writer.
- **Execution** Read the live sequence index and membership bitmap already
  maintained by the cache. Fill complete runs when positions are all visible
  and inspect individual positions for the remaining words. Temporary
  snapshots without a live index use the general writer. The mask has the
  same contents and no new persistent storage.
- **Validation and removal** Compare complete masks and guard cells across
  membership changes, shifts, restores, sliding windows and partial bitmap
  words. Compare native and Wasm mask creation separately from model timing.
  Remove when upstream uses equivalent live membership and position bounds.

## Dense causal prefill masks from ordered KV cells

- **Patch** `llama-kv-ordered-prefill-mask.patch` against llama.cpp
  `7dca4a8daa`, after `llama-kv-causal-decode-bitmap.patch`.
- **Scope** Cover a single stream and sequence, at least eight causal queries
  and 256 dense columns, with no ALiBi or spatial position constraints. The
  standard SWA mode and ordinary causal attention are supported.
- **Execution** Check that the sequence owns every cell in the live prefix
  and that the positions form at most two sorted physical runs, including a
  wrapped cache. Find the visible intervals for each query by binary search
  and fill the mask directly. Other layouts use the general mask writer.
  There are no new allocations or changes to cache storage.
- **Validation and removal** Check F16 and F32 masks, including padding,
  wrapped and duplicate positions, sequence ownership, and fallback for
  disordered cells. Remove when upstream can fill equivalent ordered spans
  without per-column updates.

## Direct SG16 vector attention query pairs

- **Patch** `ggml-webgpu-vec-pair-qk.patch` against llama.cpp `7dca4a8daa`.
  Apply it in both WebGPU recipes after the prior attention overlays.
- **Scope** Select complete KV32 tiles for Q1, D128, 24 query heads,
  8 K/V heads, 1,280, 3,072, or 4,096 cache slots, and a single stream
  on fixed SG16.
  The indexed F16 mask path uses direct, separate F16 K/V bindings,
  F32 queries and output, sinks, and zero ALiBi and logit soft cap.
- **Contract** Reuse one query packet for two keys and retain each dot
  product's arithmetic order. The shader checks for 16 participating lanes
  and falls back to the existing loop for partial participation or a partial
  tile. The mask, softmax, value loops, bindings, parameters, and storage
  requirements follow the existing pipeline.
- **Validation and removal** The native recorder checks factory cache
  identity, adjacent fallback cases, emitted shader, dispatch order and
  buffer slices. Guarded shader comparisons on llvmpipe cover dense,
  tail-masked and wrapped sliding-window masks. Physical-device and
  full-model performance require separate measurement. Remove when
  upstream provides an equivalent direct vector kernel.
