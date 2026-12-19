# All-pools QSA selection

QSA is Qwen Sparse Attention. All-pools selection depends on the architecture's
graph and applies across model distributions and quantizations.

## Exact scope

The optimization applies to the Qwen4Exp graph with a KV cache when attention
uses a mask over the full KV width. If the padded pool count fits the selection
budget, ranking selects every pool. Visible scores are nonnegative because the
indexer multiplies rectified dot products by positive head weights. The
visibility input is zero or negative infinity. Only membership affects this
mask. Skipping ranking also requires `n_kv + n_slots <= 2^24`, so the F32
scatter can redirect each dead slot to its own dump row exactly.

Upstream can also select a list of KV rows for each group of queries
(`n_group > 0`). Flash attention reads these rows in the selected order, which
can affect floating-point accumulation even when every pool fits. This path
keeps upstream scoring, ranking, row lists and masks. Backends that fail the
row-list probe, including the pinned WebGPU backend, use the full-width mask.
The Clef2 graph runs without a KV cache and keeps its own upstream selection.

The optimized graph substitutes visibility for scoring, repeats the pool member
table without sorting or indirect gathering, and shares the final selection mask
within a graph only through the same pool-input object and the same mask type.
The graph derives selection from pool visibility and tail membership. Flash
attention uses an F16 selection, while the other path uses F32. The selected
rows become one contiguous two-dimensional mask before upstream reshapes it
for the K/V cache streams.

For single-token decode with one stream and at most 8,192 KV cells, the host
fills one shared mask from the pool visibility and tail tables. All QSA layers
consume the same input tensor. The scheduler can stage a single copy per device,
bounded to 16 KiB for F16 or 32 KiB for F32. The host also fills the mask during
prefill when KV offload is enabled and the first QSA layer's pooled cache is
resident on that layer's WebGPU device. Prefill requires one cache stream, at
most 8,192 KV cells per row, and a total mask payload of at most 1 MiB. The
scheduler copies the shared mask to the consuming devices. Larger masks and
other prefill placements retain the graph-built mask.

Both mask implementations preserve sequence visibility, cell holes, the
incomplete tail and the upstream mask layout. Every layer updates raw and pooled
key caches before entering the fast path. Larger shapes retain scoring and
ranking, including the device-probed `TOP_K_MASK` and its scatter fallback.
The optimization leaves the cache format and public runtime ABI unchanged.

## Build composition

`LCB_QSA_ALL_POOLS` is independent of `LCB_FILE_BACKED_PLE`. Preparation
applies QSA after the optional file-backed changes to the same private
`src/models/qwen4exp.cpp` and header tree. The upstream llama target retains
its own source list and unity build settings. The vendor checkout stays intact.
`source-preparation.json` records the actual patch, input and output identities.
A changed patch context fails preparation. C++ compilation and the native
reference/optimized regressions check type and behavioral compatibility; a
comment change alone does not require refreshing hand-maintained hashes.

Disable the option explicitly for the reference build. Build and link reference
and optimized executables separately; changing a runtime label on one binary
would not constitute a comparison. Distribution build commands state the option
explicitly so provenance does not infer it from a default.

## Regression scope

The native fixture has four layers (two QSA attention layers), representative
Q3_K or Q4_K matrix quantization, an IQ4_NL file-backed embedding table, and an F16
control. It is a small synthetic model, **not** the real UD-Q3_K_XL or UD-Q4_K_XL
weights. Its 64-pool budget deliberately crosses the upstream padded-pool boundary.

The trace covers prefill, one-token reuse, a live boundary crossing, state restore
and re-crossing, copied-prefix sequence divergence/removal, EOS boundaries, and
mixed token/embedding input, plus simultaneous distinct sequences on a unified
cache after a supported prefix copy. PLE forbids assigning multiple sequence IDs
to one input token; the test does not bypass that upstream restriction. `compareQsaTraces` in the typed regression runner requires byte-identical finite logits
and checks that the executed native graph actually skipped scoring below the
threshold and resumed it above. Comparing a baseline binary with itself fails
that graph-coverage requirement.

The runner checks both the native fused mask and an explicitly forced unfused
mode in each independently built implementation. The census counts the
`CONT` or `TOP_K_MASK` selection once across its per-stream reshape views. It
also observes attention reading the host input during single-token decode and
checks that native CPU prefill still computes its selection within the graph. It
requires fused execution in the fused reference and ranked phases, rejects it in
the unfused mode, and also requires byte-identical fused/unfused output traces.
Before the first decode, the fixture disables row lists on these contexts so
both mask implementations are exercised even on a unified cache.
The ordinary trace explicitly disables flash attention and requires F32 masks.
An additional F16-weight control explicitly enables flash attention, requires
observed selection masks to be F16, and repeats both comparisons.

Each flash trace also uses a fresh single-stream context with upstream
selection enabled. A 17-token prompt exercises a partial final group and a
single token exercises an individual list. The fixture checks that each QSA
layer ranks pools and consumes a row list with an F16 mask. These logits join
the byte comparison, while the mask census remains specific to full-width masks.

The F16 flash traces check that regular and compact QSA caches share a
sequence-state compatibility ID and serialized size. For row lists, the
fused trace restores 259 tokens into the compact cache and completes the
65th pool with the next token. For full-width masks, both traces restore
251 tokens and check the transition from 64 to 128 padded candidates.
The optimized run must resume ranking after updating the compact cache
while ranking was skipped. Each check restores the resulting state into
the regular cache. The next logits after each transfer and throughout the
transition must be finite and byte-identical to those from the source context.

The recorded node census is not an individual-operation timing. Do not use its
run time as a clean performance benchmark. `benchmark` omits the census; even that
is a synthetic native workload, not an Apple WebGPU or full-model speed result.

## Upstream coupling

On an upstream update, review nonnegative scoring, visibility semantics,
row-list selection and how the full-width mask consumes each pick. The
[ranked WebGPU path](../upstream-patches/README.md#ranked-qsa-on-webgpu) also
depends on the pooled-cache gather and its placement on the layer's device.
The native comparison exercises the CPU graph.

## Reproducible native comparison

On Linux with the pinned submodule, Node dependencies and native compiler
already available, run from the repository root:

```sh
npm run tooling:build
node build/tooling/tests/runtimes/llama-cpp/tools/qsa.test-support.js \
  --checkout-root "$PWD" --tooling-root "$PWD/build/tooling" \
  --output-root /tmp/bicore-qsa-regression --toolchain-root "$PWD/.tools" \
  --local --jobs 2
```

The runner downloads nothing, configures independent reference/optimized builds,
links two different libraries, and generates local fixtures for F16, Q3_K and
Q4_K. Commands, exit statuses, fixture/library identities, finite output traces
and graph censuses are saved in `<output-root>/qsa-results`. `status.json`
is authoritative for the most recent run; a failed rerun does not make earlier
comparison files valid. Compiler intermediates are reusable, but configuration,
fixtures and traces are not skipped. Constant or nonfinite model outputs, a
baseline compared to itself, missing phases and changed observation schedules
are rejected. Capturing metadata does not request per-node completion. The census also
requires fewer final selection masks, proving that graph-local sharing executes
rather than merely being present in source code. An independent F32 arithmetic
test exhibits the rounding counterexample beyond the exact-index range.

Run the comparison when updating the relevant upstream or changing the QSA
path. The comparison exercises native CPU correctness and keeps its results in
the selected work directory. Production Wasm compilation and package assembly
remain independent of the comparison.

## Composed-source provenance

The runtime build selects QSA explicitly in its typed preparation options. The
prepared-source receipt identifies the applied patch, final coherent source tree
and selected options. Freeze reconstructs the expected preparation for each
profile and compares it with the variant's recorded preparation and actual
compiler inputs. File-backed PLE and QSA compose in the same private source tree;
the final Qwen translation unit includes both selected changes.

Disabling QSA is an explicit reference/diagnostic build option, not a model-name
heuristic. Source and artifact digests identify bytes; consumers update their
pins only after building and validating real distribution artifacts.
