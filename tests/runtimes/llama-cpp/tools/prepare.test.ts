import assert from 'node:assert/strict';
import { cp, mkdir, mkdtemp, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { runtimePath, upstreamPath } from '#runtimes/llama-cpp/tools/config';
import { prepareSources, verifyPreparedSources } from '#runtimes/llama-cpp/tools/prepare';
import { patchDirectory, webgpuPatches } from '#runtimes/llama-cpp/tools/recipe';

const sourceRoot = process.cwd();

test('source preparation reports owned implementation fragments before applying patches', async () => {
  await using directory = {
    path: await mkdtemp(join(tmpdir(), 'llama-fragment-source-test-')),
    async [Symbol.asyncDispose]() {
      await rm(this.path, { recursive: true, force: true });
    },
  };
  const runtime = join(directory.path, runtimePath);
  const native = join(runtime, 'native');
  const patches = join(runtime, patchDirectory);
  await mkdir(native, { recursive: true });
  await mkdir(patches, { recursive: true });
  const upstream = join(directory.path, 'upstream');
  await mkdir(upstream);
  const prepare = () => prepareSources({
    inputs: { compileRoot: directory.path, upstreamRoots: { llama: upstream } },
    output: join(directory.path, 'prepared'),
    options: { target: 'wasm', webgpu: false, gpuProfile: false, fileRows: false, qsa: false, mtmdMode: 'cpu' },
    python: 'python3',
  });
  await writeFile(join(native, 'unreferenced.inc'), '');
  await assert.rejects(prepare, /Implementation fragment .* at native\/unreferenced\.inc\./u);
  await rename(join(native, 'unreferenced.inc'), join(native, 'provider.cpp'));
  await writeFile(join(native, 'provider.cpp'), `\
// Runtime implementation.
# include "local/fragment.inc"
`);
  await assert.rejects(prepare, /Implementation fragment .* at native\/provider\.cpp:2\./u);
  await writeFile(join(native, 'provider.cpp'), '');
  await writeFile(join(patches, 'profile-optional.patch'), `\
diff --git a/provider.cpp b/provider.cpp
--- a/provider.cpp
+++ b/provider.cpp
@@ -1,2 +1,2 @@
 #include "existing-upstream.inc"
-#include "removed-upstream.inc"
+# include <new-fragment.inc>
`);
  await assert.rejects(prepare, /Implementation fragment .* at .*profile-optional\.patch:7\./u);
  await writeFile(join(patches, 'profile-optional.patch'), `\
diff --git a/new.inc b/new.inc
new file mode 100644
index 0000000..e69de29
`);
  await assert.rejects(prepare, /Implementation fragment .* at .*profile-optional\.patch:1\./u);
});

test('concrete normal/profile recipes preserve order and isolate dedicated templates', () => {
  const normal = webgpuPatches({ mode: 'normal' });
  const profile = webgpuPatches({ mode: 'profile' });
  for (const patches of [normal, profile]) {
    assert.equal(patches.length, new Set(patches.map(patch => patch.file)).size);
    const singleSync = patches.findIndex(patch => patch.file === 'llama-sampler-single-sync.patch');
    const rawGreedy = patches.findIndex(patch => patch.file === 'llama-sampler-raw-greedy.patch');
    const grammarGreedy = patches.findIndex(patch => patch.file === 'llama-sampler-grammar-greedy.patch');
    assert.ok(singleSync >= 0 && singleSync < rawGreedy && rawGreedy < grammarGreedy);
    assert.ok(grammarGreedy < patches.findIndex(patch => patch.file.includes('matmul-vec4-layout')));
    const splitReadback = patches.findIndex(patch => patch.file === 'ggml-webgpu-split-batch-readback.patch');
    assert.ok(splitReadback >= 0 && splitReadback < patches.findIndex(patch => patch.file === 'ggml-webgpu-defer-split-readback.patch'));
    const directIndexer = patches.findIndex(patch => patch.file === 'ggml-webgpu-qsa-direct-indexer.patch');
    const compactPool = patches.findIndex(patch => patch.file === 'ggml-webgpu-qsa-compact-pool.patch');
    assert.ok(directIndexer >= 0 && directIndexer < compactPool);
    assert.equal(patches.find(patch => patch.file === 'ggml-webgpu-iq3s-row-split.patch')?.target, 'iq3s');
    assert.equal(patches.find(patch => patch.file === 'ggml-webgpu-indexed-iq2-s-field-loads.patch')?.target, 'iq3s');
    assert.equal(patches.find(patch => patch.file === 'ggml-webgpu-indexed-iq3-xxs-selected-code.patch')?.target, 'iq3s');
    assert.equal(patches.find(patch => patch.file === 'ggml-webgpu-aligned-word-load.patch')?.target, 'word-template');
    assert.equal(patches.find(patch => patch.file === 'ggml-webgpu-gdn-cache-inplace.patch')?.target, 'llama-webgpu');
    const gdnReload = patches.findIndex(patch => patch.file === 'ggml-webgpu-gdn-t1-state-reload.patch');
    const gdnVec4 = patches.findIndex(patch => patch.file === 'ggml-webgpu-gdn-t1-state-vec4.patch');
    assert.ok(gdnReload >= 0 && gdnReload < gdnVec4);
    assert.equal(patches.find(patch => patch.file === 'ggml-webgpu-qsa-stock-ties.patch')?.target, 'llama-webgpu');
    assert.equal(patches.find(patch => patch.file === 'ggml-webgpu-qwen4-attention-gate-fusion.patch')?.target, 'llama-webgpu');
  }
  assert.equal(normal.some(patch => patch.file.endsWith('-profile.patch')), false);
  const rankedSelectorProfile = 'ggml-webgpu-ranked-prefill-profile-selector.patch';
  assert.equal(normal.some(patch => patch.file === rankedSelectorProfile), false);
  assert.ok(profile.findIndex(patch => patch.file === rankedSelectorProfile)
    > profile.findIndex(patch => patch.file === 'ggml-webgpu-ranked-prefill-template.patch'));
  const qsaTopologyTemplate = 'ggml-webgpu-qsa-t1-topology-template-profile.patch';
  assert.equal(normal.some(patch => patch.file === qsaTopologyTemplate), false);
  assert.ok(profile.findIndex(patch => patch.file === qsaTopologyTemplate)
    > profile.findIndex(patch => patch.file === rankedSelectorProfile));
  const hcRows4Template = 'ggml-webgpu-hc-k8192-r4-template.patch';
  for (const patches of [normal, profile]) {
    assert.ok(patches.findIndex(patch => patch.file === hcRows4Template)
      > patches.findIndex(patch => patch.file === 'ggml-webgpu-bf16-k2048-four-rows.patch'));
  }
  assert.equal(normal.some(patch => patch.file === 'llama-webgpu-profile-sample-phases.patch'), false);
  assert.ok(profile.findIndex(patch => patch.file === 'llama-webgpu-profile-sample-phases.patch')
    > profile.findIndex(patch => patch.file === 'llama-sampler-grammar-greedy.patch'));
  assert.equal(normal.some(patch => patch.file === 'llama-webgpu-profile-grammar-rank.patch'), false);
  assert.ok(profile.findIndex(patch => patch.file === 'llama-webgpu-profile-grammar-rank.patch')
    > profile.findIndex(patch => patch.file === 'llama-webgpu-profile-sample-phases.patch'));
  assert.ok(profile.some(patch => patch.file === 'ggml-webgpu-q8-diagnostic.patch'));
  assert.ok(profile.findIndex(patch => patch.file === 'ggml-webgpu-q8-diagnostic.patch') < profile.findIndex(patch => patch.file === 'ggml-webgpu-matmul-vec4-layout-profile.patch'));
});

test('Wasm32 WebGPU prepares the sampling provider and embeds its canonical and dedicated shaders', { timeout: 120000 }, async () => {
  await using directory = {
    path: await mkdtemp(join(tmpdir(), 'llama-argsort-source-test-')),
    async [Symbol.asyncDispose]() {
      await rm(this.path, { recursive: true, force: true });
    },
  };
  const { receipt } = await prepareSources({
    inputs: { compileRoot: sourceRoot, upstreamRoots: { llama: join(sourceRoot, upstreamPath) } },
    output: join(directory.path, 'prepared'),
    options: { target: 'wasm', webgpu: true, gpuProfile: false, fileRows: false, qsa: true, mtmdMode: 'webgpu' },
    python: 'python3',
  });
  for (const name of ['argsort.wgsl', 'argsort_merge.wgsl', 'mul_mat_fwht_1024.wgsl', 'flash_attn_tile.wgsl',
    'flash_attn_tile_body.tmpl', 'flash_attn_vec_split.wgsl', 'flash_attn_vec_reduce.wgsl', 'flash_attn_decls.tmpl',
    'set_rows.wgsl',
    'gated_delta_net.wgsl', 'row_norm.wgsl', 'unary.wgsl', 'log1p_f32.tmpl', 'mul_mat_reg_tile.wgsl', 'mul_mat_decls.tmpl',
    'mul_mat_vec.wgsl']) {
    const shader = `ggml/src/ggml-webgpu/wgsl-shaders/${name}`;
    const prepared = receipt.outputs[shader];
    assert.ok(prepared);
    assert.notEqual(prepared.sha256, receipt.inputs[shader]?.sha256);
    assert.deepEqual(receipt.shaders['ggml-webgpu-aligned-word-load-shaders.hpp']?.[name], prepared);
  }
  for (const [name, header] of [
    ['add_cast_f16.wgsl', 'ggml-webgpu-add-cast-f16-shaders.hpp'],
    ['hc_post_rms_single_token.wgsl', 'ggml-webgpu-hc-shaders.hpp'],
    ['mul_mat_f32_shared_weight_row.wgsl', 'ggml-webgpu-f32-shared-weight-row-shaders.hpp'],
    ['mul_mat_id_q4_k_m64.wgsl', 'ggml-webgpu-indexed-q4-k-m64-shaders.hpp'],
    ['mul_mat_id_q5_q6_m64.wgsl', 'ggml-webgpu-indexed-q4-k-m64-shaders.hpp'],
    ['mul_mat_id_k64_m64_loop.tmpl', 'ggml-webgpu-indexed-q4-k-m64-shaders.hpp'],
    ['ssm_conv_gate.wgsl', 'ggml-webgpu-ssm-conv-gate-shaders.hpp'],
    ['short_conv_concat_state.wgsl', 'ggml-webgpu-short-conv-residual-shaders.hpp'],
    ['ssm_conv_state_silu.wgsl', 'ggml-webgpu-short-conv-residual-shaders.hpp'],
    ['indexed_vec_mask.wgsl', 'ggml-webgpu-indexed-vec-mask-shaders.hpp'],
    ['indexed_vec_mask_block.wgsl', 'ggml-webgpu-indexed-vec-mask-shaders.hpp'],
    ['flash_attn_gqa.wgsl', 'ggml-webgpu-flash-attn-gqa-shaders.hpp'],
    ['flash_attn_ranked_tile_index.wgsl', 'ggml-webgpu-flash-attn-ranked-tile-shaders.hpp'],
    ['flash_attn_ranked_tile_select.wgsl', 'ggml-webgpu-flash-attn-ranked-tile-shaders.hpp'],
    ['flash_attn_ranked_tile_finite.wgsl', 'ggml-webgpu-flash-attn-ranked-tile-shaders.hpp'],
    ['flash_attn_ranked_tile_pair.wgsl', 'ggml-webgpu-flash-attn-ranked-tile-shaders.hpp'],
    ['flash_attn_finite_kv_select.wgsl', 'ggml-webgpu-finite-kv-select-shaders.hpp'],
    ['q4_prefill_geglu.wgsl', 'ggml-webgpu-q4-prefill-geglu-shaders.hpp'],
    ['dense_q4_swiglu.wgsl', 'ggml-webgpu-dense-q4-swiglu-shaders.hpp'],
    ['q4_k_half_pairs_stage.tmpl', 'ggml-webgpu-quant-half-pairs-shaders.hpp'],
    ['mul_mat_vec_acc.tmpl', 'ggml-webgpu-q8-subgroup-shaders.hpp'],
    ['mul_mat_vec_q_acc.tmpl', 'ggml-webgpu-aligned-word-load-shaders.hpp'],
    ['q8_subgroup_matvec.wgsl', 'ggml-webgpu-q8-subgroup-shaders.hpp'],
    ['mul_mat_id_vec.wgsl', 'ggml-webgpu-aligned-word-load-shaders.hpp'],
    ['iq3s_id_subgroup.wgsl', 'ggml-webgpu-iq3s-id-subgroup-shaders.hpp'],
    ['iq3s_coacc.wgsl', 'ggml-webgpu-iq3s-coacc-shaders.hpp'],
    ['indexed_iq3s_swiglu.wgsl', 'ggml-webgpu-indexed-iq3s-swiglu-shaders.hpp'],
    ['mul_mat_id_group.wgsl', 'ggml-webgpu-mul-mat-id-group-shaders.hpp'],
    ['mul_mat_id_group_decls.tmpl', 'ggml-webgpu-mul-mat-id-group-shaders.hpp'],
    ['qsa_radix_topk.wgsl', 'ggml-webgpu-qsa-ranked-shaders.hpp'],
    ['lightning_indexer_qsa_subgroup8.wgsl', 'ggml-webgpu-qsa-ranked-shaders.hpp'],
    ['qsa_ranked_dispatch.wgsl', 'ggml-webgpu-qsa-ranked-shaders.hpp'],
    ['qwen4_attention_gate.wgsl', 'ggml-webgpu-qwen4-attention-gate-shaders.hpp'],
    ['qwen4_shared_expert_hc.wgsl', 'ggml-webgpu-qwen4-shared-expert-hc-shaders.hpp'],
  ] as const) {
    const prepared = receipt.outputs[`ggml/src/ggml-webgpu/wgsl-shaders/${name}`];
    assert.ok(prepared);
    assert.deepEqual(receipt.shaders[header]?.[name], prepared);
  }
  const accumulator = 'mul_mat_vec_acc.tmpl';
  const expertTailHeader = 'ggml-webgpu-shared-expert-tail.hpp';
  const expertTailShader = 'shared_expert_tail.wgsl';
  const headerOutput = receipt.outputs[`ggml/src/ggml-webgpu/${expertTailHeader}`];
  const shaderOutput = receipt.outputs[`ggml/src/ggml-webgpu/wgsl-shaders/${expertTailShader}`];
  assert.ok(headerOutput);
  assert.ok(shaderOutput);
  assert.deepEqual(headerOutput, receipt.runtimeInputs[`native/webgpu/${expertTailHeader}`]);
  assert.deepEqual(shaderOutput, receipt.runtimeInputs[`native/webgpu/${expertTailShader}`]);
  assert.deepEqual(receipt.shaders['ggml-webgpu-shared-expert-tail-shaders.hpp']?.[expertTailShader], shaderOutput);
  assert.equal(receipt.shaders['ggml-webgpu-aligned-word-load-shaders.hpp']?.[expertTailShader], undefined);
  for (const [directory, name] of [
    ['ggml/include', 'ggml-webgpu-qwen4-attention-gate-hint.h'],
    ['ggml/include', 'ggml-webgpu-qwen4-verification-hint.h'],
    ['ggml/src/ggml-webgpu', 'ggml-webgpu-qwen4-attention-gate.hpp'],
    ['ggml/src/ggml-webgpu/wgsl-shaders', 'qwen4_attention_gate.wgsl'],
    ['ggml/src/ggml-webgpu/wgsl-shaders', 'indexed_iq3s_swiglu.wgsl'],
    ['ggml/src/ggml-webgpu', 'ggml-webgpu-qwen4-t1-plan.hpp'],
    ['ggml/src/ggml-webgpu/wgsl-shaders', 'flash_attn_ranked_tile_index.wgsl'],
    ['ggml/src/ggml-webgpu/wgsl-shaders', 'flash_attn_ranked_tile_select.wgsl'],
    ['ggml/src/ggml-webgpu/wgsl-shaders', 'flash_attn_ranked_tile_finite.wgsl'],
    ['ggml/src/ggml-webgpu/wgsl-shaders', 'flash_attn_ranked_tile_pair.wgsl'],
    ['ggml/src/ggml-webgpu', 'ggml-webgpu-qwen4-shared-expert-hc.hpp'],
    ['ggml/src/ggml-webgpu/wgsl-shaders', 'qwen4_shared_expert_hc.wgsl'],
    ['ggml/include', 'ggml-webgpu-paired-q6-buft.h'],
    ['ggml/src/ggml-webgpu', 'ggml-webgpu-paired-q6-buffer.hpp'],
    ['ggml/src/ggml-webgpu', 'ggml-webgpu-paired-q6-storage.hpp'],
  ] as const) {
    const output = receipt.outputs[`${directory}/${name}`];
    assert.ok(output);
    assert.deepEqual(output, receipt.runtimeInputs[`native/webgpu/${name}`]);
  }
  assert.ok(receipt.patches.some(entry => entry.file === 'qwen4exp-attention-gate-fusion-hint.patch'));
  assert.ok(receipt.patches.some(entry => entry.file === 'ggml-webgpu-indexed-iq3s-swiglu.patch'));
  assert.ok(receipt.patches.some(entry => entry.file === 'ggml-webgpu-qwen4-verification-attention.patch'));
  const rankedPostSubmit = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-ranked-prefill-post-submit.patch');
  const rankedPair = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-ranked-prefill-pair.patch');
  assert.ok(rankedPostSubmit >= 0 && rankedPair > rankedPostSubmit);
  const rankedWide = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-ranked-prefill-256.patch');
  assert.ok(rankedWide > rankedPair);
  const midcontext = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-ranked-prefill-midcontext.patch');
  assert.ok(midcontext > rankedWide);
  for (const name of ['ggml-webgpu-ranked-prefill.hpp', 'ggml-webgpu-ranked-prefill-layout.hpp']) {
    const path = `ggml/src/ggml-webgpu/${name}`;
    const record = receipt.patches[rankedWide]?.files.find(entry => entry.path === path);
    assert.ok(record);
    const mid = receipt.patches[midcontext]?.files.find(entry => entry.path === path);
    assert.ok(mid);
    assert.equal(record.beforeSha256, receipt.runtimeInputs[`native/webgpu/${name}`]?.sha256);
    assert.equal(mid.beforeSha256, record.afterSha256);
    assert.equal(mid.afterSha256, receipt.outputs[path]?.sha256);
    assert.notEqual(record.beforeSha256, record.afterSha256);
    assert.notEqual(mid.beforeSha256, mid.afterSha256);
  }
  const sampling = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-qwen4-sampling-provider.patch');
  const finiteKv = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-qsa-finite-kv.patch');
  assert.ok(sampling >= 0 && finiteKv > sampling);
  assert.ok(receipt.patches.some(entry => entry.file === 'ggml-webgpu-qwen4-q4-verifier-template.patch'));
  assert.ok(receipt.patches.some(entry => entry.file === 'ggml-webgpu-qwen4-q4-verifier.patch'));
  assert.ok(receipt.patches.some(entry => entry.file === 'ggml-webgpu-bf16-k2048-four-rows.patch'));
  const pairedBuffer = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-paired-q6-buffer.patch');
  const pairedModel = receipt.patches.findIndex(entry => entry.file === 'qwen4exp-paired-q6-projections.patch');
  assert.ok(pairedBuffer >= 0 && pairedModel > pairedBuffer);
  const t1Request = receipt.patches.findIndex(entry => entry.file === 'qwen4exp-webgpu-t1-request.patch');
  const t1Plan = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-qwen4-t1-plan.patch');
  const t1Hc = receipt.patches.findIndex(entry => entry.file === 'ggml-webgpu-qwen4-shared-expert-hc.patch');
  assert.ok(t1Request > pairedModel && t1Plan > t1Request && t1Hc > t1Plan);
  const accumulatorPath = `ggml/src/ggml-webgpu/wgsl-shaders/${accumulator}`;
  const indexedPatches = receipt.patches.filter(entry => entry.target === 'iq3s');
  assert.deepEqual(receipt.shaders['ggml-webgpu-aligned-word-load-shaders.hpp']?.[accumulator],
    receipt.outputs[accumulatorPath]);
  assert.equal(indexedPatches[0]?.files.find(entry => entry.path === accumulatorPath)?.beforeSha256,
    receipt.outputs[accumulatorPath]?.sha256);
  assert.equal(indexedPatches.at(-1)?.files.find(entry => entry.path === accumulatorPath)?.afterSha256,
    receipt.shaders['ggml-webgpu-iq3s-id-subgroup-shaders.hpp']?.[accumulator]?.sha256);
  assert.deepEqual(receipt.shaders['ggml-webgpu-f32-matvec-epilogue-shaders.hpp']?.[accumulator], receipt.inputs[accumulatorPath]);
});

test('GPU-profile Wasm64 prepares the production window and its profile-only encoder', { timeout: 120000 }, async () => {
  await using directory = {
    path: await mkdtemp(join(tmpdir(), 'llama-production-profile-source-test-')),
    async [Symbol.asyncDispose]() {
      await rm(this.path, { recursive: true, force: true });
    },
  };
  const { receipt } = await prepareSources({
    inputs: { compileRoot: sourceRoot, upstreamRoots: { llama: join(sourceRoot, upstreamPath) } },
    output: join(directory.path, 'prepared'),
    options: { target: 'wasm', webgpu: true, gpuProfile: true, fileRows: true, qsa: true, mtmdMode: 'webgpu' },
    python: 'python3',
  });
  const names = receipt.patches.map(patch => patch.file);
  const window = names.indexOf('ggml-webgpu-qwen4-window-provider.patch');
  const production = names.indexOf('ggml-webgpu-production-profile.patch');
  assert.ok(window >= 0 && production > window);
  const shared = names.indexOf('ggml-webgpu-profile-shared-graph.patch');
  const attribution = names.indexOf('ggml-webgpu-prefill-attribution-profile.patch');
  assert.ok(shared > window && attribution > shared && production > attribution);
  assert.ok(names.indexOf('ggml-webgpu-ranked-prefill-256.patch') > production);
  assert.ok(names.indexOf('ggml-webgpu-ranked-prefill-midcontext.patch') > names.indexOf('ggml-webgpu-ranked-prefill-256.patch'));
  for (const name of ['llama-webgpu-window-profile-host.patch', 'ggml-webgpu-q8-diagnostic.patch']) {
    assert.ok(names.includes(name));
  }
  const shaderHeader = 'ggml-webgpu-qwen4-embedded-shaders.hpp';
  assert.ok(receipt.outputs[`ggml/src/ggml-webgpu/${shaderHeader}`]);
  for (const source of ['qwen4_exact.wgsl', 'qwen4_row_directory_resident_embedding.wgsl', 'qwen4_window_retention.wgsl']) {
    assert.ok(receipt.shaders[shaderHeader]?.[source]);
    assert.deepEqual(receipt.shaders[shaderHeader][source], receipt.runtimeInputs[`native/qwen4-pair/wgsl/${source}`]);
  }
  assert.ok(names.indexOf('ggml-webgpu-qwen4-translation-unit.patch') > production);
  const providerSource = 'ggml/src/ggml-webgpu/ggml-webgpu-qwen4.cpp';
  assert.ok(receipt.runtimeInputs[`native/qwen4-pair/${providerSource}`]);
  assert.deepEqual(receipt.outputs[providerSource], receipt.runtimeInputs[`native/qwen4-pair/${providerSource}`]);
});

test('coherent source preparation preserves previous output and unchanged mtimes', { timeout: 120000 }, async () => {
  await using directory = {
    path: await mkdtemp(join(tmpdir(), 'llama-source-test-')),
    async [Symbol.asyncDispose]() {
      await rm(this.path, { recursive: true, force: true });
    },
  };
  const temporary = directory.path;
  const ownedSource = join(temporary, 'owned');
  const runtime = join(ownedSource, runtimePath);
  await cp(join(sourceRoot, runtimePath, 'native'), join(runtime, 'native'), { recursive: true });
  await cp(join(sourceRoot, runtimePath, patchDirectory), join(runtime, patchDirectory), { recursive: true });
  const upstream = join(temporary, 'upstream');
  await cp(join(sourceRoot, upstreamPath, 'include'), join(upstream, 'include'), { recursive: true });
  await cp(join(sourceRoot, upstreamPath, 'src'), join(upstream, 'src'), { recursive: true });
  await cp(join(sourceRoot, upstreamPath, 'tools/mtmd'), join(upstream, 'tools/mtmd'), { recursive: true });
  await cp(join(sourceRoot, upstreamPath, 'common/chat.cpp'), join(upstream, 'common/chat.cpp'), { recursive: true });
  const cpuSource = 'ggml/src/ggml-cpu/ggml-cpu.c';
  const allocatorSource = 'ggml/src/ggml-alloc.c';
  for (const source of [cpuSource, allocatorSource]) {
    await cp(join(sourceRoot, upstreamPath, source), join(upstream, source));
  }
  const changedHeader = join(upstream, 'tools/mtmd/mtmd-model.h');
  await writeFile(changedHeader, `${await readFile(changedHeader, 'utf8')}\n// harmless upstream comment\n`);
  const args = { inputs: { compileRoot: ownedSource, upstreamRoots: { llama: upstream } }, output: join(temporary, 'prepared'), options: { target: 'native' as const, webgpu: false, gpuProfile: false, fileRows: true, qsa: true, mtmdMode: 'cpu' as const }, python: 'python3' };
  const first = await prepareSources(args);
  await verifyPreparedSources({ prepared: first });
  assert.ok(first.receipt.outputs[cpuSource]);
  assert.notEqual(first.receipt.outputs[cpuSource].sha256, first.receipt.inputs[cpuSource]?.sha256);
  assert.ok(first.receipt.outputs[allocatorSource]);
  assert.notEqual(first.receipt.outputs[allocatorSource].sha256, first.receipt.inputs[allocatorSource]?.sha256);
  assert.deepEqual(first.receipt.patches.filter(entry => entry.file.startsWith('qwen4exp-')).map(entry => entry.file), [
    'qwen4exp-file-backed-rows.patch', 'qwen4exp-all-pools-selection.patch', 'qwen4exp-host-all-pools-mask.patch',
    'qwen4exp-ple-prefix-hash.patch', 'qwen4exp-compact-qsa-pool.patch', 'qwen4exp-strided-attention-gate.patch',
    'qwen4exp-report-file-backed-rows.patch',
  ]);
  assert.ok(first.receipt.patches.some(entry => entry.file === 'llama-bicore-memory-placement.patch'));
  assert.ok(!first.receipt.patches.some(entry => entry.file === 'llama-qwen4-resident-ple.patch'));
  const modelIdentity = first.receipt.outputs['src/models/qwen4exp.cpp'];
  assert.ok(modelIdentity);
  await verifyPreparedSources({ prepared: { ...first, receipt: { ...first.receipt, outputs: { ...first.receipt.outputs, 'src/models/qwen4exp.cpp': { ...modelIdentity, note: 'unrelated future metadata' } } } } });
  assert.ok((await readFile(join(first.root, 'tools/mtmd/mtmd-model.h'), 'utf8')).includes('// harmless upstream comment'));
  const model = join(first.root, 'src/models/qwen4exp.cpp');
  const modelHeader = join(first.root, 'src/models/models.h');
  const modelBuilder = join(first.root, 'tools/mtmd/models/qwen3vl.cpp');
  assert.ok((await readFile(model, 'utf8')).includes('file_backed'));
  assert.ok((await readFile(modelHeader, 'utf8')).includes('file_backed'));
  assert.deepEqual(await readFile(modelBuilder), await readFile(join(sourceRoot, upstreamPath, 'tools/mtmd/models/qwen3vl.cpp')));
  const before = await stat(model);
  const second = await prepareSources(args);
  assert.deepEqual(second.receipt, first.receipt);
  assert.equal((await stat(model)).mtimeMs, before.mtimeMs);
  const receiptBytes = await readFile(join(args.output, 'source-preparation.json'));
  await writeFile(join(runtime, patchDirectory, 'qwen4exp-all-pools-selection.patch'), 'invalid patch');
  await assert.rejects(prepareSources(args));
  assert.deepEqual(await readFile(join(args.output, 'source-preparation.json')), receiptBytes);
  assert.equal((await stat(model)).mtimeMs, before.mtimeMs);
  await verifyPreparedSources({ prepared: first });
  await cp(join(sourceRoot, runtimePath, patchDirectory, 'qwen4exp-all-pools-selection.patch'), join(runtime, patchDirectory, 'qwen4exp-all-pools-selection.patch'));
  await writeFile(join(upstream, 'src/models/file-backed-rows.h'), '// upstream now owns this name');
  await assert.rejects(prepareSources(args), /now exists upstream/u);
  assert.deepEqual(await readFile(join(args.output, 'source-preparation.json')), receiptBytes);
  await writeFile(model, `${await readFile(model, 'utf8')}\n// mutated after preparation\n`);
  await assert.rejects(verifyPreparedSources({ prepared: first }), /changed after preparation/u);
});
