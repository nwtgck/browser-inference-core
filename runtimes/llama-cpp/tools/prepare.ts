import { cp, copyFile, lstat, mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import type { PreparationOptions, PreparationReceipt } from '#dto/llama-cpp';
import type { FileIdentity } from '#dto/shared';

import { directory, regularFileIdentities, fileIdentity, isContained, optionalStat, regularFile, treeIdentity } from '#tools/shared/files';
import { withOutputDirectories } from '#tools/shared/output';
import { temporaryDirectory } from '#tools/shared/temporary-directory';
import { applyPatch, type PatchReceipt } from '#tools/source/patches';
import { generateWgsl } from '#tools/source/wgsl';
import { runtimePath, type Configuration } from '#runtimes/llama-cpp/tools/config';
import { compactCpuRoutes, modelPatches, mtmdPatches, patchDirectory, qwen4PairSources, wasmCpuPatches, webgpuPatches, type SourceMode } from '#runtimes/llama-cpp/tools/recipe';

const webgpuBase = 'ggml/src/ggml-webgpu';
const shaderBase = `${webgpuBase}/wgsl-shaders`;
const derivedShaders = {
  'ssm_conv_silu.wgsl': 'ssm_conv.wgsl',
  'ssm_conv_gate.wgsl': 'ssm_conv.wgsl',
  'mul_mat_id_group.wgsl': 'mul_mat_id.wgsl',
  'mul_mat_id_group_decls.tmpl': 'mul_mat_decls.tmpl',
  'mul_mat_id_gather_logical32.wgsl': 'mul_mat_id_gather.wgsl',
  'mul_mat_reg_tile_half_pairs.wgsl': 'mul_mat_reg_tile.wgsl',
  'mul_mat_half_pairs_decls.tmpl': 'mul_mat_decls.tmpl',
  'quant_half_pairs_inner_loops.tmpl': 'quant_inner_loops.tmpl',
} as const;

export type CompileInputs = { compileRoot: string; upstreamRoots: Readonly<Record<string, string>> };
export type PreparedSources = { root: string; receipt: PreparationReceipt };

async function copyInput({ source, destination }: { source: string; destination: string }): Promise<void> {
  await regularFile({ path: source });
  await mkdir(dirname(destination), { recursive: true });
  await copyFile(source, destination);
}

async function copyCompanion({ source, destination }: { source: string; destination: string }): Promise<void> {
  if (await optionalStat({ path: destination })) {
    throw new Error(`Companion file now exists upstream: ${destination}`);
  }
  await copyInput({ source, destination });
}

async function copySourceTree({ source, destination }: { source: string; destination: string }): Promise<void> {
  await directory({ path: source });
  await cp(source, destination, {
    recursive: true,
    filter: async path => {
      if (basename(path).toLowerCase() === '.git') {
        return false;
      }
      if ((await lstat(path)).isSymbolicLink()) {
        throw new Error(`Linked upstream source is not accepted: ${path}`);
      }
      return true;
    },
  });
}

function requireSeparate({ source, output }: { source: string; output: string }): void {
  if (isContained({ root: source, path: output }) || isContained({ root: output, path: source })) {
    throw new Error(`Preparation output overlaps its inputs: ${output}`);
  }
}

async function rejectImplementationFragments({ owned, nativeFiles, patchRoot }: {
  owned: string; nativeFiles: readonly string[]; patchRoot: string;
}): Promise<void> {
  const include = /^[ \t]*#[ \t]*include[ \t]*(?:"[^"\r\n]*\.inc"|<[^>\r\n]*\.inc>)/iu;
  const addedFragment = /^diff --git [^\r\n]*\.inc"?\r?\nnew file mode /imu;
  const reject = ({ location }: { location: string }) => {
    throw new Error(`Implementation fragment (.inc) at ${location}. Use a compiled source file or a self-contained header.`);
  };
  for (const path of nativeFiles) {
    if (/\.inc$/iu.test(path)) {
      reject({ location: path });
    }
    if (!/\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx)$/iu.test(path)) {
      continue;
    }
    const source = await readFile(join(owned, path), 'utf8');
    const line = source.split(/\r?\n/u).findIndex(text => include.test(text));
    if (line !== -1) {
      reject({ location: `${path}:${line + 1}` });
    }
  }
  // Scan authored additions for every profile. A context or removal line can
  // refer to a fragment owned by the unmodified upstream checkout.
  for (const name of (await readdir(patchRoot)).sort()) {
    if (!name.endsWith('.patch')) {
      continue;
    }
    const patch = await readFile(join(patchRoot, name), 'utf8');
    const path = `${patchDirectory}/${name}`;
    const addedFile = addedFragment.exec(patch);
    if (addedFile) {
      reject({ location: `${path}:${patch.slice(0, addedFile.index).split('\n').length}` });
    }
    const line = patch.split(/\r?\n/u).findIndex(text => text.startsWith('+') && include.test(text.slice(1)));
    if (line !== -1) {
      reject({ location: `${path}:${line + 1}` });
    }
  }
}

function shaderInputs({ original, patched, iq3s, words }: { original: string; patched: string; iq3s: string; words: string }): Record<string, Record<string, string>> {
  const common = { 'common_decls.tmpl': join(words, shaderBase, 'common_decls.tmpl') };
  const accumulator = { 'mul_mat_vec_acc.tmpl': join(original, shaderBase, 'mul_mat_vec_acc.tmpl') };
  const edited = ({ names }: { names: readonly string[] }): Record<string, string> => Object.fromEntries(names.map(name => [name, join(patched, shaderBase, name)]));
  const upstream = ({ names }: { names: readonly string[] }): Record<string, string> => Object.fromEntries(names.map(name => [name, join(original, shaderBase, name)]));
  return {
    'ggml-webgpu-indexed-vec-mask-shaders.hpp': edited({ names: ['indexed_vec_mask.wgsl', 'indexed_vec_mask_block.wgsl'] }),
    'ggml-webgpu-flash-attn-gqa-shaders.hpp': edited({ names: ['flash_attn_gqa.wgsl'] }),
    'ggml-webgpu-finite-kv-select-shaders.hpp': edited({ names: ['flash_attn_finite_kv_select.wgsl'] }),
    'ggml-webgpu-qsa-private-o-shaders.hpp': edited({ names: ['flash_attn_finite_kv_private_select.wgsl', 'flash_attn_vec_private_o.wgsl'] }),
    'ggml-webgpu-flash-attn-ranked-tile-shaders.hpp': edited({
      names: [
        'flash_attn_ranked_tile_index.wgsl', 'flash_attn_ranked_tile_select.wgsl', 'flash_attn_ranked_tile_finite.wgsl', 'flash_attn_ranked_tile_pair.wgsl',
        'flash_attn_ranked_tile_octet.wgsl',
      ],
    }),
    'ggml-webgpu-iq3s-coacc-shaders.hpp': edited({ names: ['iq3s_coacc.wgsl'] }),
    'ggml-webgpu-indexed-iq3s-swiglu-shaders.hpp': edited({ names: ['indexed_iq3s_swiglu.wgsl'] }),
    'ggml-webgpu-iq3s-prefill-shaders.hpp': edited({
      names: [
        'mul_mat_id_iq3s_hybrid_gather.wgsl', 'mul_mat_id_iq3s_hybrid_main.wgsl', 'mul_mat_id_iq3xxs_hybrid_main.wgsl', 'iq3_paired_prefill_body.tmpl',
      ],
    }),
    'ggml-webgpu-add-cast-f16-shaders.hpp': edited({ names: ['add_cast_f16.wgsl'] }),
    'ggml-webgpu-hc-shaders.hpp': edited({ names: ['hc_pre.wgsl', 'hc_post.wgsl', 'hc_post_rms_single_token.wgsl'] }),
    'ggml-webgpu-f32-shared-weight-row-shaders.hpp': edited({ names: ['mul_mat_f32_shared_weight_row.wgsl'] }),
    'ggml-webgpu-qsa-ranked-shaders.hpp': edited({
      names: [
        'lightning_indexer_qsa.wgsl', 'lightning_indexer_qsa_subgroup8.wgsl', 'qsa_radix_topk.wgsl',
        'top_k_mask_qsa_fill.wgsl', 'top_k_mask_qsa_scatter.wgsl', 'qsa_ranked_dispatch.wgsl',
        'top_k_mask_qsa_one_tile.wgsl',
      ],
    }),
    'ggml-webgpu-moe-sum-shaders.hpp': edited({ names: ['moe_expert_sum.wgsl'] }),
    'ggml-webgpu-shared-expert-tail-shaders.hpp': edited({ names: ['shared_expert_tail.wgsl'] }),
    'ggml-webgpu-qwen4-shared-expert-hc-shaders.hpp': edited({ names: ['qwen4_shared_expert_hc.wgsl'] }),
    'ggml-webgpu-qwen4-attention-gate-shaders.hpp': edited({ names: ['qwen4_attention_gate.wgsl'] }),
    'ggml-webgpu-scale-unary-shaders.hpp': edited({ names: ['scale_unary.wgsl'] }),
    'ggml-webgpu-rms-scale-shaders.hpp': { 'rms_norm_scale.wgsl': join(patched, shaderBase, 'row_norm.wgsl') },
    'ggml-webgpu-ssm-conv-silu-shaders.hpp': edited({ names: ['ssm_conv_silu.wgsl'] }),
    'ggml-webgpu-ssm-conv-gate-shaders.hpp': edited({ names: ['ssm_conv_gate.wgsl'] }),
    'ggml-webgpu-short-conv-residual-shaders.hpp': edited({ names: ['short_conv_residual.wgsl', 'short_conv_concat_state.wgsl', 'ssm_conv_state_silu.wgsl'] }),
    'ggml-webgpu-short-conv-dynamic-shaders.hpp': edited({ names: ['short_conv_dynamic.wgsl'] }),
    'ggml-webgpu-depth-mix-shaders.hpp': edited({ names: ['depth_normalize.wgsl', 'depth_scores.wgsl', 'depth_blend.wgsl', 'depth_blend_staged.wgsl', 'depth_blend_copy.wgsl'] }),
    'ggml-webgpu-l2-clip-shaders.hpp': edited({ names: ['l2_clip.wgsl'] }),
    'ggml-webgpu-router-tail-shaders.hpp': edited({ names: ['router_tail.wgsl', 'router_tail_merged.wgsl'] }),
    'ggml-webgpu-situ-shaders.hpp': edited({ names: ['situ_packed.wgsl'] }),
    'ggml-webgpu-loop-controller-shaders.hpp': edited({ names: ['loop_controller.wgsl'] }),
    'ggml-webgpu-dense-q4-swiglu-shaders.hpp': edited({ names: ['dense_q4_swiglu.wgsl'] }),
    'ggml-webgpu-indexed-q4-prefill-swiglu-shaders.hpp': edited({
      names: ['indexed_q4_prefill_gather.wgsl', 'indexed_q4_prefill_swiglu.wgsl'],
    }),
    'ggml-webgpu-q4-geglu-shaders.hpp': edited({ names: ['q4_geglu.wgsl'] }),
    'ggml-webgpu-q4-prefill-geglu-shaders.hpp': edited({ names: ['q4_prefill_geglu.wgsl'] }),
    'ggml-webgpu-mul-mat-id-gather-logical32-shaders.hpp': edited({ names: ['mul_mat_id_gather_logical32.wgsl'] }),
    'ggml-webgpu-indexed-q4-k-m64-shaders.hpp': edited({
      names: ['mul_mat_id_q4_k_m64.wgsl', 'mul_mat_id_q5_q6_m64.wgsl', 'mul_mat_id_k64_m64_loop.tmpl'],
    }),
    'ggml-webgpu-q8-subgroup-shaders.hpp': { ...common, ...edited({ names: ['mul_mat_vec_acc.tmpl', 'q8_subgroup_matvec.wgsl'] }) },
    'ggml-webgpu-iq3s-id-subgroup-shaders.hpp': { ...common, ...edited({ names: ['iq3s_id_subgroup.wgsl'] }), 'mul_mat_vec_acc.tmpl': join(iq3s, shaderBase, 'mul_mat_vec_acc.tmpl') },
    'ggml-webgpu-mul-mat-id-group-shaders.hpp': {
      ...common,
      ...edited({ names: ['mul_mat_id_group.wgsl', 'mul_mat_id_group_decls.tmpl', 'mul_mat_id_iq4_nl_sparse.wgsl', 'iq4_pair_codes.tmpl', 'accumulate_k_packet_f16.tmpl'] }),
      ...upstream({ names: ['quant_inner_loops.tmpl'] }),
    },
    'ggml-webgpu-f32-matvec-epilogue-shaders.hpp': { ...common, ...accumulator, ...upstream({ names: ['mul_mat_vec_q_acc.tmpl'] }), ...edited({ names: ['mul_mat_vec_f32_epilogue.wgsl'] }) },
    'ggml-webgpu-quant-half-pairs-shaders.hpp': {
      ...common,
      ...edited({
        names: [
          'mul_mat_reg_tile_half_pairs.wgsl',
          'mul_mat_half_pairs_decls.tmpl',
          'q4_k_half_pairs_stage.tmpl',
          'quant_half_pairs_inner_loops.tmpl',
        ],
      }),
    },
  };
}

async function prepareWebgpu({ source, original, scratch, patchRoot, runtime, mode, guardedQwen4, profileWindow, python }: { source: string; original: string; scratch: string; patchRoot: string; runtime: string; mode: SourceMode; guardedQwen4: boolean; profileWindow: boolean; python: string }): Promise<{ patches: PatchReceipt[]; shaders: Record<string, Record<string, FileIdentity>> }> {
  await copyCompanion({
    source: join(runtime, 'native/webgpu/ggml-webgpu-shared-expert-tail.hpp'),
    destination: join(source, webgpuBase, 'ggml-webgpu-shared-expert-tail.hpp'),
  });
  await copyCompanion({
    source: join(runtime, 'native/webgpu/shared_expert_tail.wgsl'),
    destination: join(source, shaderBase, 'shared_expert_tail.wgsl'),
  });
  await copyCompanion({
    source: join(runtime, 'native/webgpu/ggml-webgpu-qwen4-attention-gate-hint.h'),
    destination: join(source, 'ggml/include/ggml-webgpu-qwen4-attention-gate-hint.h'),
  });
  await copyCompanion({
    source: join(runtime, 'native/webgpu/ggml-webgpu-qwen4-verification-hint.h'),
    destination: join(source, 'ggml/include/ggml-webgpu-qwen4-verification-hint.h'),
  });
  await copyCompanion({
    source: join(runtime, 'native/webgpu/ggml-webgpu-qwen4-attention-gate.hpp'),
    destination: join(source, webgpuBase, 'ggml-webgpu-qwen4-attention-gate.hpp'),
  });
  for (const name of [
    'indexed_q4_prefill_gather.wgsl', 'indexed_q4_prefill_swiglu.wgsl',
    'indexed_iq3s_swiglu.wgsl',
    'qwen4_attention_gate.wgsl', 'qwen4_shared_expert_hc.wgsl',
    'flash_attn_finite_kv_select.wgsl',
    'flash_attn_finite_kv_private_select.wgsl', 'flash_attn_vec_private_o.wgsl',
    'flash_attn_ranked_tile_index.wgsl', 'flash_attn_ranked_tile_select.wgsl',
    'flash_attn_ranked_tile_finite.wgsl', 'flash_attn_ranked_tile_pair.wgsl',
    'flash_attn_ranked_tile_octet.wgsl',
  ]) {
    await copyCompanion({ source: join(runtime, 'native/webgpu', name), destination: join(source, shaderBase, name) });
  }
  for (const name of [
    'ggml-webgpu-paired-q6-storage.hpp', 'ggml-webgpu-paired-q6-buffer.hpp', 'ggml-webgpu-qwen4-t1-plan.hpp',
    'ggml-webgpu-qwen4-bulk-commands.hpp',
    'ggml-webgpu-qwen4-shared-expert-hc.hpp', 'ggml-webgpu-qwen4-hc-storage.hpp', 'ggml-webgpu-qwen4-hc-buffer.hpp',
    'ggml-webgpu-ranked-prefill-layout.hpp', 'ggml-webgpu-ranked-prefill.hpp',
    'ggml-webgpu-finite-kv.hpp',
  ]) {
    await copyCompanion({ source: join(runtime, 'native/webgpu', name), destination: join(source, webgpuBase, name) });
  }
  for (const name of ['ggml-webgpu-paired-q6-buft.h', 'ggml-webgpu-qwen4-hc-buft.h', 'ggml-backend-finite-kv.h']) {
    await copyCompanion({
      source: join(runtime, 'native/webgpu', name),
      destination: join(source, 'ggml/include', name),
    });
  }

  for (const [name, originalName] of Object.entries(derivedShaders)) {
    try {
      await lstat(join(original, shaderBase, name));
      throw new Error(`Dedicated shader now exists upstream: ${name}`);
    } catch (error) {
      if (!(error instanceof Error && 'code' in error && error.code === 'ENOENT')) {
        throw error;
      }
    }
    await copyInput({ source: join(original, shaderBase, originalName), destination: join(source, shaderBase, name) });
  }
  const iq3s = join(scratch, 'iq3s');
  const words = join(scratch, 'word-template');
  await copyInput({ source: join(original, shaderBase, 'common_decls.tmpl'), destination: join(words, shaderBase, 'common_decls.tmpl') });
  const patches: PatchReceipt[] = [];
  const recipe = webgpuPatches({ mode }).filter(patch => !profileWindow ||
    (patch.file !== 'llama-webgpu-profile-sample-phases.patch' && patch.file !== 'llama-webgpu-profile-grammar-rank.patch'));
  for (const patch of recipe.filter(entry => entry.target !== 'iq3s')) {
    const sourceRoot = patch.target === 'word-template' ? words : source;
    patches.push(await applyPatch({ sourceRoot, patchRoot, patch }));
  }
  // Apply indexed-only accumulator changes on top of the shared matvec source.
  await copyInput({ source: join(source, shaderBase, 'mul_mat_vec_acc.tmpl'), destination: join(iq3s, shaderBase, 'mul_mat_vec_acc.tmpl') });
  for (const patch of recipe.filter(entry => entry.target === 'iq3s')) {
    patches.push(await applyPatch({ sourceRoot: iq3s, patchRoot, patch }));
  }
  const headers = shaderInputs({ original, patched: source, iq3s, words });
  if (guardedQwen4) {
    const guardedShaders = join(runtime, 'native/qwen4-pair/wgsl');
    const names = (await readdir(guardedShaders)).filter(name => name.endsWith('.wgsl')).sort();
    headers['ggml-webgpu-qwen4-embedded-shaders.hpp'] = Object.fromEntries(names.map(name => [name, join(guardedShaders, name)]));
  }
  const canonical: Record<string, string> = {};
  for (const name of (await readdir(join(original, shaderBase))).sort()) {
    if (name.endsWith('.wgsl') || name.endsWith('.tmpl')) {
      canonical[name] = join(original, shaderBase, name);
    }
  }
  canonical['common_decls.tmpl'] = join(words, shaderBase, 'common_decls.tmpl');
  canonical['flash_attn_decls.tmpl'] = join(source, shaderBase, 'flash_attn_decls.tmpl');
  canonical['flash_attn_tile.wgsl'] = join(source, shaderBase, 'flash_attn_tile.wgsl');
  canonical['flash_attn_tile_body.tmpl'] = join(source, shaderBase, 'flash_attn_tile_body.tmpl');
  canonical['flash_attn_staging.tmpl'] = join(source, shaderBase, 'flash_attn_staging.tmpl');
  canonical['flash_attn_vec_split.wgsl'] = join(source, shaderBase, 'flash_attn_vec_split.wgsl');
  canonical['flash_attn_vec_reduce.wgsl'] = join(source, shaderBase, 'flash_attn_vec_reduce.wgsl');
  canonical['set_rows.wgsl'] = join(source, shaderBase, 'set_rows.wgsl');
  canonical['gated_delta_net.wgsl'] = join(source, shaderBase, 'gated_delta_net.wgsl');
  canonical['mul_mat_id_vec.wgsl'] = join(source, shaderBase, 'mul_mat_id_vec.wgsl');
  canonical['mul_mat_vec.wgsl'] = join(source, shaderBase, 'mul_mat_vec.wgsl');
  canonical['mul_mat_reg_tile.wgsl'] = join(source, shaderBase, 'mul_mat_reg_tile.wgsl');
  canonical['mul_mat_decls.tmpl'] = join(source, shaderBase, 'mul_mat_decls.tmpl');
  canonical['mul_mat_vec_acc.tmpl'] = join(source, shaderBase, 'mul_mat_vec_acc.tmpl');
  canonical['mul_mat_vec_q_acc.tmpl'] = join(source, shaderBase, 'mul_mat_vec_q_acc.tmpl');
  canonical['mul_mat_fwht_1024.wgsl'] = join(source, shaderBase, 'mul_mat_fwht_1024.wgsl');
  canonical['argsort.wgsl'] = join(source, shaderBase, 'argsort.wgsl');
  canonical['argsort_merge.wgsl'] = join(source, shaderBase, 'argsort_merge.wgsl');
  canonical['row_norm.wgsl'] = join(source, shaderBase, 'row_norm.wgsl');
  canonical['unary.wgsl'] = join(source, shaderBase, 'unary.wgsl');
  canonical['log1p_f32.tmpl'] = join(source, shaderBase, 'log1p_f32.tmpl');
  canonical['rms_norm_mul.wgsl'] = join(source, shaderBase, 'rms_norm_mul.wgsl');
  headers['ggml-webgpu-aligned-word-load-shaders.hpp'] = canonical;

  // The same shader can have original, canonical and dedicated copies.
  // Require each final patched input to be selected from the tree that received it.
  const selectedInputs = new Set(Object.values(headers).flatMap(files => Object.values(files)));
  const modifiedInputs = new Map<string, { patch: string, path: string }>();
  for (const patch of patches) {
    const patchSource = patch.target === 'word-template' ? words : patch.target === 'iq3s' ? iq3s : source;
    for (const file of patch.files) {
      if (!file.path.startsWith(`${shaderBase}/`) || !/\.(?:wgsl|tmpl)$/u.test(file.path)) {
        continue;
      }
      const input = join(patchSource, file.path);
      if (file.afterSha256 === undefined) {
        modifiedInputs.delete(input);
      } else {
        modifiedInputs.set(input, { patch: patch.file, path: file.path });
      }
    }
  }
  for (const [input, { patch, path }] of modifiedInputs) {
    if (!selectedInputs.has(input)) {
      throw new Error(`Patched WebGPU shader is not selected for embedding: ${path} (${patch})`);
    }
  }

  const shaders: Record<string, Record<string, FileIdentity>> = {};
  const generator = join(original, shaderBase, 'embed_wgsl.py');
  // Each dedicated header is emitted once by the unmodified upstream generator.
  // The canonical header combines the explicit patched inputs above with the remaining upstream shaders.
  // Dedicated variants such as the fused RMS shader keep their separate headers.
  for (const [header, files] of Object.entries(headers)) {
    const shaderRoot = join(scratch, 'shaders', header.slice(0, -4));
    for (const [name, path] of Object.entries(files)) {
      await copyInput({ source: path, destination: join(shaderRoot, name) });
    }
    shaders[header] = await regularFileIdentities({ root: shaderRoot });
    await generateWgsl({ sourceRoot: shaderRoot, output: join(source, webgpuBase, header), generator, python });
  }
  switch (mode) {
  case 'profile': {
    for (const [name, output] of [
      ['webgpu-q8-diagnostic.h', 'ggml-webgpu-q8-diagnostic.h'],
      ['ggml-webgpu-q8-diagnostic-sha256.hpp', 'ggml-webgpu-q8-diagnostic-sha256.hpp'],
    ] as const) {
      await copyCompanion({ source: join(runtime, 'native/diagnostics', name), destination: join(source, webgpuBase, output) });
    }
    const rankHeader = 'grammar-rank-observation.hpp';
    await copyCompanion({ source: join(runtime, 'native/diagnostics', rankHeader), destination: join(source, 'src', rankHeader) });
    break;
  }
  case 'normal': break;
  default: {
    const _ex: never = mode;
    throw new Error(`Unknown source mode: ${String(_ex)}`);
  }
  }
  return { patches, shaders };
}

/** Prepare one coherent complete upstream tree; checkout bytes are never edited. */
export async function prepareSources({ inputs, output, options, python }: { inputs: CompileInputs; output: string; options: PreparationOptions; python: string }): Promise<PreparedSources> {
  const { target, webgpu, gpuProfile, fileRows, qsa, mtmdMode } = options;
  const guardedQwen4 = webgpu && target === 'wasm' && fileRows && qsa;
  const profileWindow = gpuProfile && guardedQwen4;
  const upstream = inputs.upstreamRoots['llama'];
  if (upstream === undefined) {
    throw new Error('Source preparation requires the llama upstream root');
  }
  if (gpuProfile && !webgpu) {
    throw new Error('GPU profile source requires WebGPU');
  }
  if (mtmdMode === 'webgpu' && !webgpu) {
    throw new Error('WebGPU mtmd source requires WebGPU');
  }
  const original = await directory({ path: upstream });
  const destination = resolve(output);
  const runtime = await directory({ path: join(inputs.compileRoot, runtimePath) });
  requireSeparate({ source: original, output: destination });
  requireSeparate({ source: join(runtime, 'native'), output: destination });
  requireSeparate({ source: join(runtime, patchDirectory), output: destination });
  await directory({ path: dirname(destination), create: true });
  let receipt: PreparationReceipt | undefined;
  await withOutputDirectories({
    destinations: [destination],
    replace: true,
    preserveUnchanged: true,
    prepare: async ({ paths }) => {
      const prepared = paths[0];
      if (prepared === undefined) {
        throw new Error('Missing preparation output');
      }
      await using scratch = await temporaryDirectory({ prefix: join(dirname(prepared), '.llama-source-') });
      const owned = join(scratch.root, 'owned');
      await cp(join(runtime, 'native'), join(owned, 'native'), { recursive: true });
      const runtimeInputs = await regularFileIdentities({ root: owned });
      const patchRoot = join(scratch.root, 'patches');
      await cp(join(runtime, patchDirectory), patchRoot, { recursive: true });
      await rejectImplementationFragments({ owned, nativeFiles: Object.keys(runtimeInputs), patchRoot });
      const root = join(prepared, 'llama.cpp');
      await copySourceTree({ source: original, destination: root });
      const inputs = await regularFileIdentities({ root });
      const patches: PatchReceipt[] = [];
      const selections: PreparationReceipt['selections'] = [];
      let shaders: Record<string, Record<string, FileIdentity>> = {};
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.allocatorUnusedLeaves }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.inklingLoopMix }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.inklingOutputRows }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.gemma4SingleOutputRow }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.gemma4SharedPleProjection }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.gemma4CompactPleLookup }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.grammarCandidateStaging }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.kvMaskDecodeReuse }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.kvCausalDecodeBitmap }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.kvOrderedPrefillMask }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: compactCpuRoutes }));
      switch (target) {
      case 'wasm':
        for (const patch of wasmCpuPatches) {
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch }));
        }
        break;
      case 'native': break;
      default: {
        const _ex: never = target;
        throw new Error(`Unknown preparation target: ${String(_ex)}`);
      }
      }
      if (webgpu) {
        const nativeContext = join(scratch.root, 'native-context.cpp');
        switch (target) {
        case 'native': await copyInput({ source: join(root, 'src/llama-context.cpp'), destination: nativeContext });
          break;
        case 'wasm': break;
        default: {
          const _ex: never = target;
          throw new Error(`Unknown preparation target: ${String(_ex)}`);
        }
        }
        const canonicalRoot = join(scratch.root, 'original');
        await cp(join(root, shaderBase), join(canonicalRoot, shaderBase), { recursive: true });
        const result = await prepareWebgpu({ source: root, original: canonicalRoot, scratch: scratch.root, patchRoot, runtime: owned, mode: gpuProfile ? 'profile' : 'normal', guardedQwen4, profileWindow, python });
        patches.push(...result.patches);
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.inklingRowViews }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.indexedHalfCpu }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.inklingIndexedHalfFlash }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.inklingPackedRelativePositions }));
        shaders = result.shaders;
        switch (target) {
        case 'native': {
        // The accepted checkpoint provider belongs to Emdawn. Preserve the
        // pre-existing native selection within the same coherent tree.
          const context = join(root, 'src/llama-context.cpp');
          const before = await fileIdentity({ path: context });
          await copyInput({ source: nativeContext, destination: context });
          selections.push({ file: 'src/llama-context.cpp', mode: 'upstream_native_context', reason: 'Native WebGPU retains the upstream context; browser checkpoint batching uses the Emdawn-only provider.', before, after: await fileIdentity({ path: context }) });
          break;
        }
        case 'wasm': break;
        default: {
          const _ex: never = target;
          throw new Error(`Unknown preparation target: ${String(_ex)}`);
        }
        }
      }
      if (fileRows) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.fileRows }));
        for (const name of ['file-backed-rows.h', 'file-backed-identity.h']) {
          await copyCompanion({ source: join(owned, 'native/io', name), destination: join(root, 'src/models', name) });
        }
      }
      // Public declarations and the loader are shared. Only a WebGPU device
      // registers the optional allocation hooks they can call.
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.modelExpertStorageRetry }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.contextExpertStorageRetry }));
      if (webgpu) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuExpertStorageRetry }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuContextStorageRetry }));
      }
      if (gpuProfile && !profileWindow) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuProfileLogitsTiming }));
      }
      if (qsa) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qsa }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qsaHostSelection }));
        if (webgpu) {
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qsaRankedPlacement }));
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qsaDirectIndexerOrder }));
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qsaStockTiesMaskOnly }));
        }
      }
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.chat }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.chatEmptyMediaMarker }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.plePrefixHash }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.boundedOutputStorage }));
      if (webgpu) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuBoundedOutputStorage }));
      }
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qsaCompactPool }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4StridedAttentionGate }));
      if (webgpu) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4AttentionGateFusionHint }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuPairedQ6Buffer }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4PairedQ6Projections }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuPairedQ6Uploads }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4T1Request }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4T1Plan }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4T1Indirect }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4SharedExpertHc }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4HcBuffer }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4Bf16HcProjections }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuPrivateUploads }));
      }
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.samplingDecodeApi }));
      if (guardedQwen4) {
        for (const path of qwen4PairSources) {
          await copyCompanion({ source: join(owned, 'native/qwen4-pair', path), destination: join(root, path) });
        }
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4EmbeddedShaders }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4GuardedPair }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4GuardedContinue }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4GuardedSuffixView }));
      } else if (webgpu && !gpuProfile && target === 'wasm') {
        const provider = 'ggml-webgpu-qwen4-sampling';
        await copyCompanion({
          source: join(owned, 'native/webgpu', `${provider}.h`),
          destination: join(root, 'ggml/include', `${provider}.h`),
        });
        for (const suffix of ['.hpp', '-ranker.hpp', '-shader.hpp']) {
          const name = provider + suffix;
          await copyCompanion({
            source: join(owned, 'native/webgpu', name),
            destination: join(root, webgpuBase, name),
          });
        }
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4SamplingProvider }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4CompactSampler }));
      }
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4WindowApi }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4RankedWindowApi }));
      if (guardedQwen4) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4SealedScheduler }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4CompactFrozenSplits }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4ContextWindow }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4SealedWindowContext }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4RankedWindowHost }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4RankedWindowContext }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4RecordStage }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4SealedPacket }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4WindowProvider }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4GuardedBindGroups }));
      }
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.modelMemoryPlacement }));
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.modelWeightPlan }));
      await copyCompanion({
        source: join(owned, 'native/abi/llama-context-progress.h'),
        destination: join(root, 'src/llama-context-progress.h'),
      });
      patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.contextProgress }));
      if (fileRows) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.reportFileRows }));
      }
      if (guardedQwen4) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.qwen4ResidentPle }));
      }
      if (webgpu) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4VerificationAttention }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4VerificationProjection }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4VerificationSharedExpert }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedPrefill }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQsaTwoKeyRows }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQsaFiniteKvEligibility }));
        if (gpuProfile) {
          const topology = 'ggml-webgpu-qsa-topology-profile.hpp';
          await copyCompanion({ source: join(owned, 'native/webgpu', topology), destination: join(root, webgpuBase, topology) });
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedPrefillProfile }));
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQsaT1TopologyProfile }));
        }
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedPrefillPostSubmit }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedPrefillPair }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedPrefillOctet }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQsaFiniteKv }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQsaFiniteMaskReuse }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4VerificationSharedDown }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4VerificationAttentionInputs }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4VerificationGdnCoefficients }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4VerificationHcDown }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuBf16T4Reduction }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuHcK8192Rows4 }));
        if (gpuProfile) {
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuHcOccupancyProfile }));
        }
        if (guardedQwen4) {
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4CaptureFiniteKv }));
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4RecordedCoverage }));
        }
      }
      if (profileWindow) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuWindowProfileHost }));
      }
      if (webgpu && gpuProfile) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuProfileSharedGraph }));
        const header = 'ggml-prefill-profile.hpp';
        await copyCompanion({ source: join(owned, 'native/webgpu', header), destination: join(root, 'ggml/include', header) });
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuPrefillAttribution }));
      }
      if (profileWindow) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuProductionProfile }));
      }
      if (webgpu) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedGrammar }));
      }
      if (webgpu && gpuProfile) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuIndexedQ8Profile }));
        switch (target) {
        case 'native':
          patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuProfileQueryNativeFixture }));
          break;
        case 'wasm': break;
        }
      }
      if (guardedQwen4) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQwen4TranslationUnit }));
      }
      if (webgpu) {
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedPrefill256 }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuRankedPrefillMidcontext }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuIndexedQ4PrefillSwiglu }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuQsaPrivateOutput }));
        patches.push(await applyPatch({ sourceRoot: root, patchRoot, patch: modelPatches.webgpuIndexedIq3sSwiglu }));
      }
      for (const patch of mtmdPatches({ mode: mtmdMode })) {
        patches.push(await applyPatch({ sourceRoot: join(root, 'tools/mtmd'), patchRoot, patch }));
      }
      const outputs = await regularFileIdentities({ root });
      receipt = { formatVersion: 1, options, upstream: treeIdentity({ files: inputs }), inputs, runtimeInputs, patches, selections, shaders, outputs };
      await writeFile(join(prepared, 'source-preparation.json'), `${JSON.stringify(receipt, undefined, 2)}\n`);
    },
  });
  if (receipt === undefined) {
    throw new Error('Source preparation did not produce a receipt');
  }
  return { root: join(destination, 'llama.cpp'), receipt };
}

/** Verify the existing prepared bytes; reporting never runs another composer. */
export async function verifyPreparedSources({ prepared }: { prepared: PreparedSources }): Promise<void> {
  const { root, receipt } = prepared;
  const files = await regularFileIdentities({ root });
  const expected = Object.entries(receipt.outputs);
  if (Object.keys(files).length !== expected.length || expected.some(([name, identity]) => files[name]?.bytes !== identity.bytes || files[name]?.sha256 !== identity.sha256)) {
    throw new Error('Prepared source bytes changed after preparation');
  }
}

/** Each distinct preparation owns the first matching profile's output directory. */
export async function collectSourceFacts({ profiles, output, prepare }: {
  profiles: Configuration['profiles'];
  output: string;
  prepare: ({ output, options }: { output: string; options: PreparationOptions }) => Promise<PreparedSources>;
}): Promise<Record<string, PreparationReceipt>> {
  type Preparation = { output: string; options: PreparationOptions; receipt?: PreparationReceipt };
  const unique = new Map<string, Preparation>();
  const byProfile = new Map<string, Preparation>();
  for (const [profile, config] of Object.entries(profiles)) {
    const options: PreparationOptions = { target: 'wasm', webgpu: config.webgpu, gpuProfile: config.gpuProfile === true, fileRows: config.memory64, qsa: true, mtmdMode: config.webgpu ? 'webgpu' : 'cpu' };
    const key = JSON.stringify(options);
    let preparation = unique.get(key);
    if (!preparation) {
      preparation = { output: join(output, profile), options };
      unique.set(key, preparation);
    }
    byProfile.set(profile, preparation);
  }

  // Bound concurrent full-tree copies, patch applications and verification reads.
  const pending = [...unique.values()];
  async function worker(): Promise<void> {
    for (let job = pending.shift(); job; job = pending.shift()) {
      const prepared = await prepare({ output: job.output, options: job.options });
      await verifyPreparedSources({ prepared });
      job.receipt = prepared.receipt;
    }
  }
  const workers = [worker(), worker()];
  try {
    await Promise.all(workers);
  } catch (error) {
    // No writer may outlive the caller's cleanup of the publication workspace.
    pending.length = 0;
    await Promise.allSettled(workers);
    throw error;
  }

  const result: Record<string, PreparationReceipt> = {};
  for (const [profile, preparation] of byProfile) {
    if (!preparation.receipt) {
      throw new Error(`Missing source preparation for ${profile}`);
    }
    result[profile] = preparation.receipt;
  }
  return result;
}
