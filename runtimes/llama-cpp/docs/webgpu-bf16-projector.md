# WebGPU vision BF16 storage

The pinned llama.cpp has BF16-left/F32-right matrix multiplication and BF16 row lookup in WebGPU.
Storage support alone does not establish complete-model compatibility or speed.
BF16 means Brain Floating Point 16; F16/F32 mean 16/32-bit floating point.

## Load-time selection in the same runtime

Every existing profile and variant exposes the same versioned storage API.
There is no extra Wasm asset, profile, variant or build directory for retention.
`LCB_WEBGPU_BF16_PROJECTOR` continues to control the reviewed WebGPU loader
integration. Ordinary builds include both storage policies in that integration.

`mtmd_init_from_file` remains unchanged and selects `legacy-expand`. Its parameter
record keeps its upstream layout. New callers use the
C declarations in `native/vision/mtmd-vision-bf16.h`:

```c
uint32_t mtmd_vision_bf16_storage_version(void);
struct mtmd_context * mtmd_init_from_file_with_vision_bf16_storage(
    const char * path, const struct llama_model * text_model,
    const struct mtmd_context_params params, int32_t storage);
enum mtmd_vision_bf16_storage mtmd_context_vision_bf16_storage(
    const struct mtmd_context * context);
```

Version 1 defines `MTMD_VISION_BF16_STORAGE_LEGACY_EXPAND=0` and
`MTMD_VISION_BF16_STORAGE_RETAIN_CHECKED=1`. The init argument is a raw i32 so
unknown values can be rejected before enum conversion, file I/O or allocation.
The generated schema, types, normalized pointer ABI and JSPI exports include
these functions and constants just like the other mtmd functions.

The selected mode is fixed before loading and immutable for that context.
Changing mode requires freeing and reloading the projector; include mode in any
host context-reuse identity. Separate contexts can use different modes in the
same module, including progress-callback reentry. No process-global or
thread-local selector is used. The query returns the requested policy, not proof
of actual backend placement; null returns `MTMD_VISION_BF16_STORAGE_INVALID=-1`.

| Request | Behavior |
| --- | --- |
| Legacy / old init | Established WebGPU BF16-to-F32 expansion |
| Retain with actual WebGPU | Original BF16 storage with role/graph/placement checks |
| Retain requesting GPU vision without WebGPU | Explicit failure, without CPU retry |
| Explicit CPU load | Original upstream storage/execution, not WebGPU acceptance |
| Unknown storage value | Failure before file I/O |

Audio-only loads keep their original behavior in every profile. The existing
loader modality classification rejects unsupported retained GPU vision before
weight allocation, without reparsing the file. Audio policy and non-BF16 weight
types remain unchanged. Model files are never
rewritten. Retention is opt-in; this core does not change consumer defaults.
New runtime capability metadata records both modes and the legacy default.
Normal distribution accepts the shared runtime; obsolete build-time storage
selection is rejected rather than published as a runtime-selected comparison.

## Checked retention contract

A WebGPU vision load first checks the actual weight roles against the pinned
private `mtmd_model` fields. Reviewed projector enums are MLP/MLP-norm,
Qwen2/2.5/3VL, Gemma 3, Gemma4V, Gemma4UV, LFM2/3VL, Muse Glimmer and
Muse Glimmer 1.5. This is a conservative role
allowlist, not a complete real-model compatibility list. If BF16 weights exist,
unreviewed projectors, BF16 norms/patch kernels/interpolated position tables and
Gemma 3's custom BF16 transposed projection are rejected. Standard F16 Gemma 3
projection stays F16. A load without BF16 weights does not need that role gate.

Gemma4UV is deliberately narrower than Gemma4V: only the contiguous 2D image
`mm_input_proj_w` is reviewed. It is the direct left operand of `MUL_MAT` in the
pinned `models/gemma4uv.cpp`. It does not inherit the common transformer-layer
roles or Gemma4V's BF16 position-table lookup. BF16 patch, position, norm and bias
weights are rejected; non-BF16 types retain their existing behavior. Audio
`mm.a.input_projection.weight` belongs to a separate context and is not added to
this vision allowlist. The official Gemma 4 12B QAT q4_0 projector inspected for
this change has one BF16 image projection and nine F32 image tensors. This is
not permission to retain every 2D tensor or a guarantee for arbitrary repacks.

Muse Glimmer and Muse Glimmer 1.5 share the same transformer and three direct
projector operands, `mm_0_w`, `mm_1_w` and `mm_2_w`. The 1.5 video path pools
the activations before pixel shuffle. Both paths use the same three matrices
after the shuffle. BF16 position tables, temporal patch kernels, normalization
and bias weights remain excluded. In a 1.5 INT4 projector with Q4_1 and Q8_0
transformer weights and BF16 projections of 6144 × 4096, 4096 × 4096 and
4096 × 6656, retention saves 132 MiB of weight payload compared with expansion.

Every reservation and encoding checks retained weights and their views:

- Accept only contiguous BF16-left/F32-input `MUL_MAT` and BF16 `GET_ROWS`.
  Metadata-only views must retain original storage.
- Reject weight-side CONT/CPY/DUP/casts, unsupported operands, shapes, strides,
  byte spans, view bounds and dispatch envelopes before large graph allocation.
  Row lookup is limited to 65,535 output rows, avoiding an unreviewed 2D path.
- Require target backend support for the actual operation and weight buffer type.
  Commit scheduler assignments only after the entire plan passes.
- After reserve/allocation, require unchanged weight-input identities. After
  allocation, also check actual backend assignment and reject a weight buffer
  shared with input or output. The mixed BF16/F32 overlap path is not assumed safe.

Failures stop load/encode; they do not silently retry in F32 or on CPU. Load
returns null and encode returns false through the existing failure boundaries.
With warmup disabled, graph rejection can first occur at encoding. Original
upstream graph-allocation failure handling is preserved. These checks are not a
generic malicious-GGUF validator or a complete detector of activation copies.

## Storage, loading and lifetime

For original BF16 payload B and other weight payload C, retention aims for C+B
instead of C+2B resident tensor bytes. Alignment, graph buffers, driver staging,
physical GPU memory and overlapping old/new contexts are separate quantities.
There is no all-F32 arithmetic or universal bit-identity claim: existing upstream
BF16 kernels and intermediate precision remain unchanged. Retention can be slower;
matched model/device/variant/image measurements are needed before adoption.

Retained WebGPU loads use a reusable 512 KiB raw reader for all loaded tensor
types and a loader-local 32 MiB logical queued-byte budget, including bounded
head/tail write overhead. Ordinary `ggml_backend_tensor_set` owns partial-word
BF16 writes; there is no replacement WebGPU upload API. Checked source-byte totals
and stream offsets differ from expanded destination sizes.

The queue drains before exceeding its budget, at completion and on stack
unwinding, before the owning weight buffer can be destroyed. Cancellation is
checked initially, around chunks, after waits, after the last write and after
final drain. Truncation and arithmetic overflow fail explicitly. The budget is
not a physical-memory guarantee. Existing backend fatal validation/device-loss
behavior is unchanged; no recoverable device-loss API is added.

Legacy conversion keeps its bounded 1.5 MiB scratch (0.5 MiB BF16 input + 1 MiB
F32 output) and twofold converted resident payload. Finite BF16 values are exactly
representable in F32. Neither policy promises equal whole-model output/speed.

## Diagnostics

Legacy successful allocated loads keep their existing record:

```text
lcb_clip: bf16-f32 tensors=<count> source_bytes=<original> destination_bytes=<expanded>
```

Retained WebGPU loads use separate metadata records:

```text
lcb_clip: bf16-storage mode=retain-checked tensors=<BF16 count> source_bytes=<BF16 payload> resident_bytes=<BF16 payload> scratch_bytes=<raw reader capacity> queue_budget_bytes=<logical window>
lcb_clip: retained graph consumers=<checked consumers> webgpu_compute_bytes=<scheduler buffers> cpu_compute_bytes=<scheduler buffers>
```

Both preserve `lcb_clip: matmul placement cpu=... webgpu=... other=... cpu_bf16=...`
after allocation. These are metadata, not timings or physical-memory readings.
Absence of a record is not zero or success; `no_alloc` emits no load success.
Requested mode, actual backend and retained-weight count are distinct facts.
New records omit model paths, tensor names and tensor values.

### Metadata classification and a single-load report

`native/vision/mtmd-vision-bf16-diagnostics.h` adds a separate version-1 interface.
It does not change the two storage modes or add a native automatic retry.

- `mtmd_vision_bf16_classify_metadata` reads only the supplied modality flag and
  projector metadata strings. A nonempty common projector name takes precedence
  over the vision name. Unknown, missing, malformed or overlong metadata is
  `UNKNOWN`; audio-only metadata is `NOT_APPLICABLE`. `REVIEWED` is a family
  review decision, not a statement about the weights or device in a given file.
  `UNREVIEWED` means review is pending; it must not be presented as proof that
  retention is impossible. `LEGACY_FIRST` is reserved for a reviewed decision
  to prefer established storage; no current family uses it.
- `mtmd_init_from_file_with_vision_bf16_report` performs exactly one strict load.
  It takes the existing parameters, raw storage i32, caller-owned report pointer
  and exact report size. A missing report or incorrect size returns null without
  touching the report or opening a file. Unknown storage is reported as an
  invalid-mode failure before I/O.
- A successful load reports `SUCCEEDED`. Only dedicated review refusals before
  resident vision weight allocation/upload report `RETENTION_REFUSED`, a
  projector/weight review reason, `PREUPLOAD` and `CLEANUP_COMPLETE`, after the
  failed constructor has unwound. Invalid known layouts, missing backends,
  I/O, allocation, cancellation and graph failures report ordinary failure.
  Error text is not a retry protocol. General failure phase stays `UNKNOWN`.

The report is fixed-width and caller-owned: version, size, status, reason, phase
and cleanup, each four bytes. Generated record layout and pointer lowering are
authoritative; callers must not hard-code target offsets. Metadata classification
does not read GGUF tensor contents. The host decides whether to load directly in
legacy mode and whether a dedicated completed preupload refusal justifies one
legacy retry. Explicit retention can remain strict. A retry must not reload the
language model or proceed after cancellation. A successful requested-policy
query alone does not prove GPU placement or reduced physical memory.

## Legacy execution cost

Storage selection is read at context initialization and graph boundaries, not
inside every WebGPU operation. Legacy mode skips role inspection and returns
from retained graph preparation before collecting weights or walking nodes.
The retained reader allocates scratch only when used; the legacy queue is empty
and submits no extra wait. Existing placement diagnostics remain unchanged in
scope. Empty helper state and a few branches still have a cost; these source
properties are not a measured guarantee of equal latency.

## Maintenance and validation

The vendor checkout is unchanged. Preparation applies the retained-storage and
loader patches to one coherent private mtmd subtree. All model consumers use the
same private declarations, including unity builds. The ordinary C++ source and
public headers establish the API and role contracts; compatibility checks and
recorded source identities have distinct responsibilities. CPU builds preserve
API plumbing without claiming WebGPU retention.

The explicit projector review inventory is compiled in the actual loader in
every profile. A locally mandatory `-Wswitch-enum` diagnostic makes a newly
added upstream enum fail compilation until its disposition is reviewed. The
negative compile test inserts an unclassified enumerator into the prepared
upstream declaration and compiles the complete production loader, rather than a
copy of its switch. Do not generate missing cases into `UNREVIEWED` automatically.

This detects new family identifiers, not every new BF16 opportunity or risk.
An existing family can gain tensor roles, storage types, dimensions or a
data-dependent graph without changing its enum. Actual dtype/shape comes from
the GGUF file. Role checks and real upstream graph fixtures cover those separate
boundaries; they cannot exhaust all possible files and shapes. An explicit
`UNREVIEWED` inventory keeps pending work visible without claiming it is complete.

Native CPU contracts and synthetic upstream graph fixtures are distinct from
actual model loading, WebGPU execution and image quality. Current entry/loader
fixtures exercise the complete prepared translation units with controlled external
boundaries and small synthetic GGUF inputs. The ABI tests cover the scalar
signature and target layouts. Actual trained-model loading and device measurements
remain separate gates.

Retire legacy expansion only after matched target-model evidence supports the
change. Remove independent loader safety/diagnostics only when upstream provides
equivalent behavior. New shaders or widened model-role acceptance require their
own semantic review and are not implied by this storage API.

### Gemma4UV regression coverage

The `tests/runtimes/llama-cpp/native/cpu` suite uses the pinned upstream graph builder
for small fixtures and the 12B projector dimensions (3840-wide embeddings,
48-pixel effective patches, 1120-entry x/y tables). It checks square/rectangular
images, including the 70/1120-patch bounds, and exactly one original BF16 image
projection consumer. It does not run preprocessing or a complete model on WebGPU.
Role tests reject audio contamination, non-projection BF16 weights, shared-layer
roles, name-only matches, malformed dimensions and non-contiguous layouts.
Preparation records the actual `gemma4uv.cpp` input; graph tests check the accepted
role and dimensions rather than treating every source edit as a behavioral change.

`tests/runtimes/llama-cpp/native/support/mtmd-logger.cpp` supplies the pinned logger state only for standalone tests
that omit `mtmd.cpp`; it is not part of a distributed runtime. The vendor tree,
model builder, shaders, legacy storage policy and consumer defaults are unchanged.
