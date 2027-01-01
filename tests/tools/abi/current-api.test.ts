import { READ_ENV_BICORE_LLAMA_ABI_SCHEMA, READ_ENV_BICORE_SD_ABI_SCHEMA } from '#tools/shared/node-env';
import assert from 'node:assert/strict';
import test from 'node:test';
import { decodeAbiSchema, type AbiField, type AbiSchema, type AbiType } from '#dto/shared';
import { readJson } from '#tools/shared/json';
import { abiSchemaFingerprint } from '#tools/abi/schema';

const llamaSchema = READ_ENV_BICORE_LLAMA_ABI_SCHEMA();
const imageSchema = READ_ENV_BICORE_SD_ABI_SCHEMA();

function verifyRecordGraph({ schema }: { schema: AbiSchema }): void {
  const names = new Set(schema.records.map(record => record.name));
  function inspect({ type }: { type: AbiType }): void {
    switch (type.kind) {
    case 'record': assert.ok(type.record && names.has(type.record), `Unresolved record: ${type.record}`);
      break;
    case 'array':
      assert.ok(type.element, 'Array elements retain their ABI/public kinds');
      inspect({ type: type.element.abiType });
      break;
    case 'void': case 'pointer': case 'integer': case 'float': break;
    default: {
      const exhaustive: never = type.kind;
      throw new Error(String(exhaustive));
    }
    }
  }
  for (const record of schema.records) {
    for (const field of record.fields) {
      inspect({ type: field.abiType });
    }
  }
  for (const fn of schema.functions) {
    inspect({ type: fn.abiType });
    for (const parameter of fn.parameters) {
      inspect({ type: parameter.abiType });
    }
  }
}

test('actual llama metadata preserves current multimodal, batch, callback and record contracts', { skip: llamaSchema === undefined }, async () => {
  assert.ok(llamaSchema);
  const schema = await readJson({ path: llamaSchema, decode: decodeAbiSchema });
  assert.equal(schema.schemaSha256, abiSchemaFingerprint({ schema }));
  verifyRecordGraph({ schema });
  const functions = new Map(schema.functions.map(fn => [fn.name, fn]));
  for (const name of ['ggml_gallocr_new_child', 'ggml_gallocr_can_reuse', 'ggml_backend_sched_new_child', 'ggml_backend_sched_can_reuse', 'ggml_set_compute_type', 'ggml_get_compute_type', 'ggml_set_type', 'llama_model_n_embd_nextn', 'llama_model_n_layer_swa', 'ggml_backend_tensor_copy_n', 'ggml_backend_tensor_get_n', 'ggml_backend_tensor_set_n', 'ggml_flash_attn_ext_rows', 'ggml_rope_set_truncate', 'mtmd_bitmap_is_voice', 'mtmd_gen_audio_get_voice', 'mtmd_gen_audio_voice_name', 'mtmd_gen_audio_read_tensor', 'mtmd_gen_state_set_ref', 'mtmd_helper_resampler_init', 'mtmd_helper_resampler_process', 'mtmd_helper_resampler_free', 'llama_batch_ext_add_embd_row', 'llama_batch_ext_set_embd_state_row', 'llama_get_ctx_other', 'llama_get_embeddings_layer_inp', 'llama_get_embeddings_nextn', 'llama_get_embeddings_nextn_ith', 'llama_get_embeddings_nextn_rows', 'llama_model_dflash_selector_top_k', 'llama_model_target_layer_ids', 'llama_model_target_layer_ids_n', 'llama_set_ctx_state_src', 'llama_set_embeddings_layer_inp', 'llama_set_embeddings_layer_inp_dev', 'llama_set_embeddings_nextn', 'llama_set_embeddings_nextn_dev', 'llama_set_embeddings_nextn_rows', 'llama_set_nextn_layer_offset', 'llama_supports_embd_row', 'mtmd_helper_support_video', 'mtmd_helper_get_capabilities', 'llama_get_model', 'ggml_flash_attn_ext_set_sinks', 'ggml_flash_attn_ext_set_bias', 'ggml_flash_attn_ext_has_indexed_bias']) {
    const fn = functions.get(name);
    assert.ok(fn, name);
    assert.ok(schema.exports.includes(fn.export), name);
  }
  for (const [name, parameterTypes] of [
    ['llama_init_from_model_with_allocation_status', ['struct llama_model *', 'const struct llama_context_params *', 'int32_t *']],
    ['llama_model_load_without_optional_expert_storage', ['const char **', 'size_t', 'const struct llama_model_params *']],
    ['llama_model_load_with_output_limit', ['const char **', 'size_t', 'const struct llama_model_params *', 'uint32_t']],
  ] as const) {
    const fn = functions.get(name);
    assert.ok(fn, name);
    assert.equal(fn.returnKind, 'pointer');
    assert.deepEqual(fn.parameters.map(parameter => parameter.cType), parameterTypes);
    assert.ok(schema.exports.includes(fn.export), name);
    assert.ok(schema.suspendingExports.includes(name), name);
  }
  for (const name of ['LLAMA_CONTEXT_INIT_OK', 'LLAMA_CONTEXT_INIT_FAILED', 'LLAMA_CONTEXT_INIT_RETRY_WITHOUT_OPTIONAL_EXPERT_STORAGE', 'LLAMA_CONTEXT_INIT_WEBGPU_ALLOCATION_FAILED']) {
    assert.ok(schema.constants.includes(name), name);
  }
  const outputPlacement = functions.get('llama_model_get_output_column_placement');
  assert.ok(outputPlacement);
  assert.equal(outputPlacement.bridge, false);
  assert.equal(outputPlacement.returnType, 'enum llama_model_output_column_placement');
  assert.equal(outputPlacement.abiType.bits, 32);
  assert.deepEqual(outputPlacement.parameters.map(parameter => parameter.cType), ['const struct llama_model *', 'uint32_t *']);
  assert.ok(schema.exports.includes(outputPlacement.export));
  assert.ok(!schema.suspendingExports.includes(outputPlacement.name));
  assert.equal(schema.constantValues?.['LLAMA_MODEL_OUTPUT_COLUMN_NOT_REQUESTED'], '0');
  assert.equal(schema.constantValues?.['LLAMA_MODEL_OUTPUT_COLUMN_NOT_EVALUATED'], '1');
  assert.equal(schema.constantValues?.['LLAMA_MODEL_OUTPUT_COLUMN_EVALUATED'], '2');
  const initializer = functions.get('mtmd_init_from_file_with_vision_bf16_storage');
  assert.ok(!functions.has('ggml_gallocr_replan_n_existing'));
  assert.ok(!schema.exports.includes('_ggml_gallocr_replan_n_existing'));
  const decodeWithSampler = functions.get('llama_decode_bicore_with_sampler');
  assert.ok(decodeWithSampler);
  assert.equal(decodeWithSampler.bridge, false);
  assert.equal(decodeWithSampler.abiType.bits, 32);
  assert.equal(decodeWithSampler.abiType.signed, true);
  assert.deepEqual(decodeWithSampler.parameters.map(parameter => parameter.cType), [
    'struct llama_context *', 'const struct llama_batch *', 'const struct llama_sampler *',
  ]);
  assert.ok(schema.exports.includes(decodeWithSampler.export));
  assert.ok(schema.suspendingExports.includes(decodeWithSampler.name));
  for (const [name, parameters] of [
    ['llama_bicore_qwen4_prepare_rows_v1', ['struct llama_context *', 'const struct llama_sampler *']],
    ['llama_decode_bicore_qwen4_pair', ['struct llama_context *', 'const struct llama_batch *', 'const struct llama_sampler *', 'uint64_t *']],
    ['llama_finish_bicore_qwen4_pair', ['struct llama_context *', 'uint64_t', 'llama_token', 'bool']],
    ['llama_finish_bicore_qwen4_pair_and_continue', ['struct llama_context *', 'uint64_t', 'llama_token', 'const struct llama_sampler *', 'uint64_t *']],
  ] as const) {
    const contract = functions.get(name);
    assert.ok(contract, name);
    assert.equal(contract.bridge, false, name);
    assert.equal(contract.abiType.bits, 32, name);
    assert.equal(contract.abiType.signed, true, name);
    assert.deepEqual(contract.parameters.map(parameter => parameter.cType), parameters, name);
    assert.ok(schema.exports.includes(contract.export), name);
    assert.ok(schema.suspendingExports.includes(name), name);
  }
  assert.ok(initializer);
  assert.equal(initializer.returnKind, 'pointer');
  assert.equal(initializer.returnType, 'struct mtmd_context *');
  assert.equal(initializer.parameters.length, 4);
  assert.equal(initializer.parameters[2]?.kind, 'record');
  assert.equal(initializer.parameters[3]?.abiType.bits, 32);
  assert.equal(initializer.parameters[3]?.abiType.signed, true);
  const getters = new Set(schema.callbackMetadata.getters.map(getter => getter.name));
  for (const name of ['ggml_op_desc', 'ggml_backend_buffer_name', 'ggml_backend_buffer_is_host', 'ggml_backend_dev_count', 'ggml_backend_dev_get', 'ggml_backend_dev_name', 'ggml_backend_dev_supports_op']) {
    assert.ok(getters.has(name), name);
  }
  for (const name of ['bicore_file_backed_rows_version', 'bicore_model_file_backed_shard']) {
    const fn = functions.get(name);
    assert.ok(fn, name);
    assert.equal(fn.export, '_' + name);
    assert.equal(fn.abiType.bits, 32);
    assert.ok(schema.callbackMetadata.getters.some(getter => getter.name === name));
  }
  assert.equal(functions.get('bicore_file_backed_rows_version')?.parameters.length, 0);
  assert.equal(functions.get('bicore_model_file_backed_shard')?.parameters[0]?.kind, 'pointer');
  for (const getter of schema.callbackMetadata.getters) {
    assert.equal(getter.export, '_' + getter.name);
    assert.ok(!schema.suspendingExports.includes(getter.export.slice(1)));
  }
  assert.ok(schema.excluded.some(entry => entry.name === 'ggml_threadpool_get_n_threads' && entry.reason.length > 0));
  for (const name of ['GGML_TYPE_PTQ1_0', 'GGML_FTYPE_MOSTLY_PTQ1_0', 'LLAMA_FTYPE_MOSTLY_PTQ1_0', 'GGML_TYPE_F8_E4M3', 'GGML_FTYPE_MOSTLY_F8_E4M3', 'LLAMA_FTYPE_MOSTLY_F8_E4M3', 'MTMD_VIDEO_TEMPLATE_QWEN3VL', 'MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER', 'MTMD_GEN_AUDIO_TYPE_CHATTERBOX', 'MTMD_GEN_AUDIO_TYPE_DRAMA3', 'MTMD_GEN_AUDIO_TYPE_REVERB']) {
    assert.ok(schema.constants.includes(name), name);
  }
  for (const name of ['GGUF_VERSION', 'GGUF_DEFAULT_ALIGNMENT']) {
    assert.ok(schema.constants.includes(name), name);
  }
  const records = new Map(schema.records.map(record => [record.name, record]));
  const fp8 = records.get('ggml_fp8_e4m3_t');
  assert.equal(fp8?.size, 1);
  assert.deepEqual(fp8?.fields.map(field => [field.name, field.kind, field.size]), [['bits', 'unsigned', 1]]);
  assert.equal(records.get('llama_model_probe_data')?.fields.find(field => field.name === 'dkl')?.cType, 'double');
  assert.equal(records.get('llama_model_quantize_params')?.fields.find(field => field.name === 'dkl_probes')?.cType, 'const struct llama_model_probe_data *');
  const context = records.get('llama_context_params');
  assert.ok(context);
  const contextFields = new Map(context.fields.map(field => [field.name, field]));
  const typeV = contextFields.get('type_v');
  assert.ok(typeV);
  // Both cache sizes need pointer alignment after a 32-bit field on Wasm64.
  let end = typeV.offset + typeV.size;
  for (const [name, cType, size] of [
    ['type_act', 'enum ggml_type', 4],
    ['moe_cache_size', 'size_t', schema.pointerBytes],
    ['moe_cache_cpu_share', 'float', 4],
    ['moe_cache_host_size', 'size_t', schema.pointerBytes],
    ['kv_offload_dir', 'const char *', schema.pointerBytes],
  ] as const) {
    const field = contextFields.get(name);
    assert.equal(field?.cType, cType, name);
    assert.equal(field.size, size, name);
    assert.equal(field.offset, Math.ceil(end / size) * size, name);
    end = field.offset + field.size;
  }
  assert.equal(contextFields.get('abort_callback')?.offset, end);
  assert.equal(contextFields.get('bicore_qwen4_pair')?.kind, 'boolean');
  const previous = context.fields.at(-2);
  const rows = context.fields.at(-1);
  assert.equal(previous?.name, 'ctx_other');
  assert.equal(previous.offset, schema.pointerBytes === 8 ? 192 : 144);
  assert.equal(previous.size, schema.pointerBytes);
  assert.equal(rows?.name, 'bicore_qwen4_defer_rows');
  assert.equal(rows.kind, 'boolean');
  assert.equal(rows.size, 1);
  assert.equal(rows.offset, previous.offset + previous.size);
  assert.equal(context.alignment, schema.pointerBytes);
  assert.equal(context.size, rows.offset + context.alignment);
  for (const [status, code] of [
    ['FAILED', -1], ['UNAVAILABLE', 0], ['DEFERRED', 1], ['READY', 2],
    ['CANCELLED', 3], ['BUSY', 4], ['UNSUPPORTED_SAMPLER', 5],
  ] as const) {
    assert.equal(schema.constantValues[`LLAMA_BICORE_QWEN4_ROWS_${status}_V1`], String(code), status);
  }
  assert.ok(records.get('mtmd_gen_audio_info')?.fields.some(field => field.name === 'n_voices'));
  assert.ok(records.get('mtmd_helper_gen_audio_inp')?.fields.some(field => field.name === 'speaker_ref'));
  assert.ok(records.get('mtmd_helper_gen_audio_inp')?.fields.some(field => field.name === 'temp' && field.cType === 'float'));
  assert.equal(records.get('mtmd_helper_init_opt')?.fields.find(field => field.name === 'audio_resample_sinc')?.kind, 'boolean');
  assert.equal(records.get('mtmd_helper_video_init_params')?.fields.find(field => field.name === 'no_pixel_aspect')?.kind, 'boolean');
  for (const [name, result, parameters] of [
    ['ggml_gated_delta_net', 'pointer', ['pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'i64']],
    ['ggml_gated_delta_net_ext', 'pointer', ['pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'boolean']],
    ['mtmd_image_tokens_get_nx', 'u64', ['pointer']],
    ['mtmd_image_tokens_get_ny', 'u64', ['pointer']],
    ['mtmd_batch_clear', 'void', ['pointer']],
    ['mtmd_batch_transfer_output', 'signed', ['pointer', 'pointer', 'pointer', 'signed', 'signed', 'signed', 'signed']],
    ['mtmd_helper_decode_batch_chunk', 'signed', ['pointer', 'pointer', 'pointer', 'pointer', 'signed', 'signed', 'signed', 'pointer', 'pointer', 'pointer']],
  ] as const) {
    const fn = functions.get(name);
    assert.ok(fn, name);
    assert.ok(schema.exports.includes(fn.export), name);
    assert.equal(fn.returnKind, result, name);
    assert.deepEqual(fn.parameters.map(parameter => parameter.kind), parameters, name);
  }
  const rangeCallback = schema.callbacks.find(callback => callback.name === 'mtmd_helper_post_decode_range_callback');
  assert.ok(rangeCallback);
  assert.equal(functions.get('mtmd_helper_decode_batch_chunk')?.parameters.at(-2)?.abiType.callback, rangeCallback.name);
  assert.equal(rangeCallback.returnKind, 'signed');
  assert.deepEqual(rangeCallback.parameters.map(parameter => parameter.kind), ['signed', 'signed', 'pointer']);
  assert.deepEqual(rangeCallback.parameters.map(parameter => parameter.abiType.bits), [32, 32, schema.pointerBytes * 8]);
  for (const name of ['stored_width', 'stored_height']) {
    const field = records.get('mtmd_helper_video_stream_info')?.fields.find(value => value.name === name);
    assert.equal(field?.kind, 'unsigned', name);
    assert.equal(field?.abiType.bits, 32, name);
  }
  assert.ok(schema.extensions?.['model-graph-v1']);
  const declarations = schema.extensionDeclarations;
  assert.ok(declarations);
  assert.deepEqual(declarations.map(value => value.extensionId).sort(), ['model-graph-v1', 'webgpu-q8-diagnostic-v1']);
  const diagnostic = declarations.find(value => value.extensionId === 'webgpu-q8-diagnostic-v1');
  assert.ok(diagnostic);
  assert.equal(diagnostic.functions.find(fn => fn.name.endsWith('_version'))?.parameters[0]?.kind, 'u64');
  const run = diagnostic.functions.find(fn => fn.name.endsWith('_run_v1'));
  assert.ok(run);
  assert.deepEqual(run.parameters.map(parameter => parameter.kind), ['u64', 'u64', 'u64', 'u64', 'unsigned']);
  assert.ok(!schema.records.some(record => record.name.startsWith('ggml_webgpu_q8_diagnostic_')));
  assert.ok(!schema.constants.some(name => name.startsWith('GGML_WEBGPU_Q8_DIAGNOSTIC_')));
  assert.ok(!schema.callbacks.some(callback => callback.name.startsWith('ggml_backend_webgpu_q8_diagnostic_')));
  const implemented = schema.extensions['webgpu-q8-diagnostic-v1'];
  if (implemented) {
    assert.deepEqual(implemented.functions, diagnostic.functions);
    for (const fn of implemented.functions) {
      assert.ok(schema.exports.includes(fn.export));
    }
    assert.ok(schema.suspendingExports.includes(run.export.slice(1)));
  } else {
    assert.ok(!schema.exports.some(name => name.startsWith('_lcb_webgpu_q8_diagnostic_')));
    assert.ok(!schema.suspendingExports.some(name => name.startsWith('lcb_webgpu_q8_diagnostic_')));
  }
});

test('sequence removal is a regular context query on both pointer widths', { skip: llamaSchema === undefined }, async () => {
  assert.ok(llamaSchema);
  const schema = await readJson({ path: llamaSchema, decode: decodeAbiSchema });
  const name = 'bicore_llama_sequence_removal_v1';
  const query = schema.functions.find(fn => fn.name === name);
  assert.ok(query);
  assert.equal(query.export, '_' + name);
  assert.equal(query.returnKind, 'signed');
  assert.deepEqual(query.parameters.map(parameter => parameter.kind), ['pointer']);
  assert.equal(query.parameters[0]?.abiType.bits, schema.pointerBytes * 8);
  assert.ok(schema.exports.includes(query.export));
  assert.ok(!schema.callbackMetadata.getters.some(getter => getter.name === name));
  assert.equal(schema.constantValues.LLAMA_BICORE_REMOVAL_UNKNOWN_V1, '0');
  assert.equal(schema.constantValues.LLAMA_BICORE_REMOVAL_PARTIAL_V1, '1');
  assert.equal(schema.constantValues.LLAMA_BICORE_REMOVAL_FULL_ONLY_V1, '2');
});

test('WebGPU memory report retains the synchronous 64-bit allocation ABI', { skip: llamaSchema === undefined }, async () => {
  assert.ok(llamaSchema);
  const schema = await readJson({ path: llamaSchema, decode: decodeAbiSchema });
  const name = 'bicore_llama_get_webgpu_memory_v1';
  const query = schema.functions.find(fn => fn.name === name);
  assert.ok(query);
  assert.equal(query.export, '_' + name);
  assert.equal(query.returnKind, 'signed');
  assert.deepEqual(query.parameters.map(parameter => parameter.kind), ['pointer', 'pointer', 'pointer', 'unsigned']);
  assert.equal(query.parameters.at(-1)?.abiType.bits, 32);
  assert.ok(schema.exports.includes(query.export));
  assert.ok(!schema.suspendingExports.includes(name));
  assert.ok(schema.callbackMetadata.getters.some(getter => getter.name === name && getter.export === query.export));
  assert.equal(schema.constantValues.LLAMA_WEBGPU_MEMORY_WEIGHTS_V1, '1');
  assert.equal(schema.constantValues.LLAMA_WEBGPU_MEMORY_STATE_V1, '2');
  assert.equal(schema.constantValues.LLAMA_WEBGPU_MEMORY_COMPUTE_V1, '4');
  assert.equal(schema.constantValues.LLAMA_WEBGPU_MEMORY_KV_CACHE_V1, '8');
  assert.equal(schema.constantValues.LLAMA_WEBGPU_MEMORY_UNCLASSIFIED_BUFFERS_V1, '1');
  const report = schema.records.find(record => record.name === 'llama_webgpu_memory_v1');
  assert.ok(report);
  for (const name of ['version', 'struct_size', 'available_bits', 'flags']) {
    const field: AbiField | undefined = report.fields.find(field => field.name === name);
    assert.ok(field, name);
    assert.equal(field.kind, 'unsigned', name);
    assert.equal(field.size, 4, name);
  }
  for (const name of ['weights_bytes', 'state_bytes', 'compute_bytes', 'kv_cache_bytes']) {
    const field: AbiField | undefined = report.fields.find(field => field.name === name);
    assert.ok(field, name);
    assert.equal(field.kind, 'u64', name);
    assert.equal(field.size, 8, name);
  }
});

test('context progress is a synchronous observer with per-attempt 64-bit byte counts', { skip: llamaSchema === undefined }, async () => {
  assert.ok(llamaSchema);
  const schema = await readJson({ path: llamaSchema, decode: decodeAbiSchema });
  const observer = schema.functions.find(entry => entry.name === 'bicore_llama_set_context_progress_v1');
  assert.ok(observer);
  assert.equal(observer.bridge, false);
  assert.equal(observer.export, '_bicore_llama_set_context_progress_v1');
  assert.ok(schema.exports.includes(observer.export));
  assert.ok(!schema.suspendingExports.includes(observer.name));
  assert.equal(observer.parameters[0]?.abiType.callback, 'llama_bicore_context_progress_callback_v1');
  const callback = schema.callbacks.find(entry => entry.name === 'llama_bicore_context_progress_callback_v1');
  assert.ok(callback);
  assert.equal(callback.returnKind, 'void');
  assert.deepEqual(callback.parameters.map(parameter => parameter.kind), ['unsigned', 'u64', 'u64']);
  assert.deepEqual(callback.parameters.map(parameter => parameter.abiType.bits), [32, 64, 64]);
});

test('model placement reports PLE and resident token embedding bytes in one snapshot', { skip: llamaSchema === undefined }, async () => {
  assert.ok(llamaSchema);
  const schema = await readJson({ path: llamaSchema, decode: decodeAbiSchema });
  const query = schema.functions.find(fn => fn.name === 'llama_model_get_bicore_memory_placement_v2');
  assert.ok(query);
  assert.equal(query.bridge, false);
  assert.equal(query.export, `_${query.name}`);
  assert.ok(schema.exports.includes(query.export));
  assert.equal(query.returnKind, 'boolean');
  assert.deepEqual(query.parameters.map(parameter => parameter.cType), ['const struct llama_model *', 'struct llama_bicore_memory_placement_v2 *']);
  assert.ok(query.parameters.every(parameter => parameter.kind === 'pointer' && parameter.abiType.bits === schema.pointerBytes * 8));
  const result = schema.records.find(record => record.name === 'llama_bicore_memory_placement_v2');
  assert.ok(result);
  assert.equal(result.size, 32);
  assert.equal(result.alignment, 8);
  assert.deepEqual(result.fields.map(field => [field.name, field.kind, field.offset, field.size]), [
    ['requested_policy', 'unsigned', 0, 4],
    ['ple_placement', 'unsigned', 4, 4],
    ['reason', 'unsigned', 8, 4],
    ['ple_bytes', 'u64', 16, 8],
    ['resident_embedding_bytes', 'u64', 24, 8],
  ]);
});

test('weight plan and synchronous host accounting retain 64-bit byte counts', { skip: llamaSchema === undefined }, async () => {
  assert.ok(llamaSchema);
  const schema = await readJson({ path: llamaSchema, decode: decodeAbiSchema });
  const callback = schema.callbacks.find(entry => entry.name === 'llama_bicore_weight_plan_callback');
  assert.ok(callback);
  assert.equal(callback.returnKind, 'boolean');
  assert.deepEqual(callback.parameters.map(parameter => parameter.kind), ['u64', 'u64']);
  assert.ok(callback.parameters.every(parameter => parameter.abiType.bits === 64));
  const params = schema.records.find(record => record.name === 'llama_model_params');
  const field = params?.fields.find(entry => entry.name === 'bicore_weight_plan_callback');
  assert.ok(field);
  assert.equal(field.kind, 'pointer');
  assert.equal(field.size, schema.pointerBytes);
  assert.equal(field.abiType.callback, callback.name);
  const name = 'bicore_llama_get_host_memory_v1';
  const query = schema.functions.find(fn => fn.name === name);
  assert.ok(query);
  assert.equal(query.returnKind, 'signed');
  assert.deepEqual(query.parameters.map(parameter => parameter.kind), ['pointer', 'pointer', 'pointer']);
  assert.ok(schema.exports.includes(query.export));
  assert.ok(!schema.suspendingExports.includes(name));
  assert.ok(schema.callbackMetadata.getters.some(getter => getter.name === name && getter.export === query.export));
});

test('actual image metadata preserves option and result handles, DGL inputs, progress and public GGML records', { skip: imageSchema === undefined }, async () => {
  assert.ok(imageSchema);
  const schema = await readJson({ path: imageSchema, decode: decodeAbiSchema });
  assert.equal(schema.schemaSha256, abiSchemaFingerprint({ schema }));
  verifyRecordGraph({ schema });
  const functions = new Map(schema.functions.map(fn => [fn.name, fn]));
  for (const name of [
    'sd_ctx_opt_create', 'sd_img_gen_opt_create', 'sd_vid_gen_opt_create', 'sd_opt_set_string', 'sd_opt_set_int', 'sd_opt_free',
    'sd_ctx_create', 'sd_ctx_free', 'sd_ctx_get_dgl_ctx', 'sd_ctx_set_progress_callback', 'sd_dgl_run', 'sd_dgl_result_free',
    'sd_result_get_image', 'sd_result_get_video', 'sd_result_get_generation_info', 'sd_result_free', 'sd_tensor_data', 'sd_tensor_free',
    'sd_browser_bf16_retention_version', 'sd_ctx_get_runtime_info', 'sd_ctx_get_memory_info', 'sd_ctx_get_model_info',
    'ggml_add', 'ggml_add_inplace', 'ggml_add1', 'ggml_add1_inplace',
    'ggml_new_tensor_2d', 'ggml_graph_plan', 'ggml_backend_cpu_set_abort_callback', 'gguf_init_from_callback',
  ]) {
    const fn = functions.get(name);
    assert.ok(fn && schema.exports.includes(fn.export), name);
  }
  const observer = functions.get('sd_bicore_set_buffer_callback_v1');
  assert.equal(observer?.bridge, false);
  assert.equal(observer?.export, '_sd_bicore_set_buffer_callback_v1');
  assert.equal(observer?.parameters[0]?.abiType.callback, 'sd_bicore_buffer_callback_v1');
  const buffers = schema.callbacks.find(item => item.name === 'sd_bicore_buffer_callback_v1');
  assert.equal(buffers?.returnKind, 'void');
  assert.deepEqual(buffers?.parameters.map(parameter => parameter.kind), ['u64', 'u64']);
  for (const [name, options] of [['sd_generate_image', 'sd_img_gen_opt_t'], ['sd_generate_video', 'sd_vid_gen_opt_t']] as const) {
    const fn = functions.get(name);
    assert.ok(fn && schema.exports.includes(fn.export), name);
    assert.ok(schema.suspendingExports.includes(name), name);
    assert.equal(fn.returnType, 'sd_status_t');
    assert.deepEqual(fn.parameters.map(parameter => parameter.cType), ['sd_ctx_t *', `const ${options} *`, 'sd_result_t **']);
  }
  assert.equal(functions.get('sd_opt_set_int')?.parameters[2]?.kind, 'i64');
  assert.equal(functions.get('sd_result_get_image')?.returnType, 'const sd_tensor_t *');
  assert.equal(functions.get('sd_ctx_set_progress_callback')?.parameters[1]?.abiType.callback, 'sd_generation_progress_cb_t');
  const records = new Map(schema.records.map(record => [record.name, record]));
  const value = records.get('sd_dgl_input_t.value');
  assert.ok(value);
  for (const name of ['tensor', 'bytes', 'string']) {
    assert.equal(value.fields.find(field => field.name === name)?.offset, 0, name);
  }
  assert.equal(records.get('sd_dgl_input_t.value.bytes')?.fields.find(field => field.name === 'size')?.size, schema.pointerBytes);
  assert.equal(records.get('sd_loading_progress_t')?.fields.find(field => field.name === 'bytes_processed')?.kind, 'u64');
  assert.equal(records.get('sd_sampling_progress_t')?.fields.find(field => field.name === 'denoised')?.abiType.record, 'sd_progress_frames_t');
  assert.equal(records.get('sd_preview_options_t')?.fields.find(field => field.name === 'filter')?.abiType.callback, 'sd_preview_filter_cb_t');
  const progress = records.get('sd_generation_progress_t');
  assert.ok(progress);
  for (const name of ['completed', 'total']) {
    const field: AbiField | undefined = progress.fields.find(value => value.name === name);
    assert.equal(field?.kind, 'i64');
    assert.equal(field?.size, 8);
    assert.equal(field?.abiType.signed, true);
  }
  assert.equal(records.get('ggml_bf16_t')?.fields[0]?.name, 'bits');
  assert.ok(records.has('ggml_cplan'));
  assert.ok(records.has('gguf_init_params'));
  assert.ok(records.has('ggml_tallocr'));
  for (const [name, kind] of [['mem_size', 'u64'], ['mem_buffer', 'pointer'], ['no_alloc', 'boolean']] as const) {
    assert.equal(records.get('ggml_init_params')?.fields.find(field => field.name === name)?.kind, kind, name);
  }
  for (const name of ['GGUF_VERSION', 'GGUF_DEFAULT_ALIGNMENT', 'SD_TYPE_BF16', 'SD_TENSOR_U8', 'SD_TENSOR_I64', 'SD_DGL_INPUT_BYTES', 'SD_STATUS_OK', 'SD_RESULT_IMAGE']) {
    assert.ok(schema.constants.includes(name), name);
  }
  const modes = ['NORMAL', 'NEOX', 'MROPE', 'VISION', 'IMROPE'].map(mode => schema.constantValues[`GGML_ROPE_TYPE_${mode}`]);
  assert.ok(modes.every(value => value !== undefined));
  assert.equal(new Set(modes).size, modes.length);
  assert.equal(schema.constantValues.GGML_N_TASKS_MAX, '-1');
  assert.ok(Number(schema.constantValues.GGML_MROPE_SECTIONS) > 0);
  const split = records.get('ggml_backend_meta_split_state')?.fields.find(field => field.name === 'ne');
  assert.equal(split?.size, 16 * Number(schema.constantValues.GGML_BACKEND_META_MAX_DEVICES) * 8);
  const contextFields = new Set(records.get('sd_model_info_t')?.fields.map(field => field.name));
  for (const name of ['batched_cfg', 'flash_attn_mode', 'conv_direct_mode', 'webgpu_bf16_type']) {
    assert.ok(contextFields.has(name), name);
  }
  const getters = new Set(schema.callbackMetadata.getters.map(getter => getter.name));
  for (const name of [
    'sd_cancel_generation', 'sd_dgl_ctx_cancel', 'sd_tensor_retain', 'sd_bicore_set_buffer_callback_v1',
    'sd_tensor_type', 'sd_tensor_rank', 'sd_tensor_dim', 'sd_tensor_byte_size', 'sd_tensor_data',
  ]) {
    assert.ok(getters.has(name), name);
  }
  for (const getter of schema.callbackMetadata.getters) {
    assert.ok(!schema.suspendingExports.includes(getter.export.slice(1)));
  }
});
