// Shared by the real browser Worker and the Node real-Wasm contract probe.

/** @import { Core, CoreModule, createAbiCaller } from 'browser-inference-core/stable-diffusion-cpp/host' */
/** @import { AllocatedPtr, AllocationPointer, CInt64, CPointer, CSdCtxT, CSdDglResultT, CSdResultT, CSdTensorT, NullablePtr, Ptr } from 'browser-inference-core/stable-diffusion-cpp/api/functions' */
/** @typedef {ReturnType<typeof createAbiCaller>['callSync']} CallSync */

/** @param {{ module: CoreModule }} input */
export function assertModuleSurface({ module }) {
  if (module._bicore_abi_version() !== 3 || module._bicore_model_io_capabilities() !== 7 || ('_sdb_load' in module && module._sdb_load !== undefined)) {
    throw Error('Wrong public surface');
  }
}

/** @param {{ core: Core }} input */
export async function assertPublicGguf({ core }) {
  // These were public macro constants before the ABI transport change. Their
  // values remain compiler-derived, separately from the chosen fixture version.
  core.constant('GGUF_VERSION');
  core.constant('GGUF_DEFAULT_ALIGNMENT');
  if (!core.readUtf8(await core.api.ggml_version()) ||
      core.readUtf8(await core.api.ggml_type_name(core.constant('GGML_TYPE_F32'))) !== 'f32' ||
      await core.api.ggml_type_size(core.constant('GGML_TYPE_F32')) !== 4n) {
    throw Error('Public GGML type/version query failed');
  }
  // Exercise both directions of the by-value record bridge with an exact scalar.
  const bf16 = core.allocRecord('ggml_bf16_t');
  try {
    await core.api.ggml_fp32_to_bf16(bf16, 1.5);
    if (core.getField('ggml_bf16_t', bf16, 'bits') !== 0x3fc0 ||
        await core.api.ggml_bf16_to_fp32(bf16) !== 1.5) {
      throw Error('GGML BF16 by-value record round trip failed');
    }
  } finally {
    core.free(bf16);
  }
  const module = core.module;
  const bytes = core.alloc(24), params = core.allocRecord('gguf_init_params');
  // The fixture's GGUF v3 header is file-format input, not an ABI enum query.
  const version = 3;
  try {
    module.HEAPU8.fill(0, Number(bytes), Number(bytes) + 24);
    const header = new DataView(module.HEAPU8.buffer, Number(bytes), 24);
    header.setUint32(0, 0x46554747, true);
    header.setUint32(4, version, true);
    core.setField('gguf_init_params', params, 'no_alloc', 1);
    const metadata = await core.api.gguf_init_from_buffer(bytes, 24n, params);
    if (metadata === 0n) {
      throw Error('Public GGUF buffer constructor failed');
    }
    try {
      if (await core.api.gguf_get_version(metadata) !== version ||
          await core.api.gguf_get_n_kv(metadata) !== 0n || await core.api.gguf_get_n_tensors(metadata) !== 0n) {
        throw Error('Public GGUF metadata query failed');
      }
      const filename = '/image-contract.gguf';
      const path = core.utf8(filename);
      try {
        if (module.UTF8ToString(Number(path), filename.length) !== filename) {
          throw Error('The module could not read the allocated GGUF path');
        }
        if (await core.api.gguf_write_to_file(metadata, path, 1) !== 1) {
          throw Error('Writing GGUF metadata failed');
        }
        const { size } = module.FS.stat(filename);
        const output = module.FS.readFile(filename);
        module.FS.unlink(filename);
        if (output.length !== size || output.length < 24 || !core.bytes(bytes, 24).every((value, index) => value === output[index])) {
          throw Error('GGUF file bytes differ from the input metadata');
        }
      } finally {
        core.free(path);
      }
    } finally {
      await core.api.gguf_free(metadata);
    }
  } finally {
    core.free(params);
    core.free(bytes);
  }
  await assertQuantizedScalarAdd({ core });
}

/** @param {{ core: Core }} input */
async function assertQuantizedScalarAdd({ core }) {
  const { api } = core;
  const params = core.allocRecord('ggml_init_params');
  try {
    core.setField('ggml_init_params', params, 'mem_size', 2n * 1024n * 1024n);
    core.setField('ggml_init_params', params, 'mem_buffer', 0n);
    core.setField('ggml_init_params', params, 'no_alloc', 0);
    const ctx = await api.ggml_init(params);
    if (!ctx) {
      throw Error('Cannot allocate a GGML context for scalar addition');
    }
    try {
      // A zero block plus 127 has exact Q8_0 scale 1. The general quantized
      // add kernel would require a full F32 row as its second input.
      const scalar = await api.ggml_new_f32(ctx, 127);
      for (const op of /** @type {const} */ (['ggml_add1', 'ggml_add1_inplace'])) {
        const row = await api.ggml_new_tensor_1d(ctx, core.constant('GGML_TYPE_Q8_0'), 32n);
        const original = await api.ggml_get_data(row);
        if (!original) {
          throw Error('Missing Q8_0 row storage');
        }
        core.bytes(original, await api.ggml_nbytes(row)).fill(0);
        const sum = await api[op](ctx, row, scalar);
        if ((await api.ggml_get_data(sum) === original) !== (op === 'ggml_add1_inplace')) {
          throw Error(`Unexpected storage for ${op}`);
        }
        const decoded = await api.ggml_cast(ctx, sum, core.constant('GGML_TYPE_F32'));
        const graph = await api.ggml_new_graph(ctx);
        await api.ggml_build_forward_expand(graph, decoded);
        const status = await api.ggml_graph_compute_with_ctx(ctx, graph, 1);
        const result = await api.ggml_get_data(decoded);
        if (status !== core.constant('GGML_STATUS_SUCCESS') || !result) {
          throw Error(`Quantized scalar addition failed for ${op}`);
        }
        const bytes = core.copyBytes(result, await api.ggml_nbytes(decoded));
        const values = new Float32Array(bytes.buffer);
        if (values.length !== 32 || !values.every(value => value === 127)) {
          throw Error(`Unexpected quantized scalar sum for ${op}`);
        }
      }
    } finally {
      await api.ggml_free(ctx);
    }
  } finally {
    core.free(params);
  }
}

/** @param {{ core: Core }} input */
async function assertGenerationOptions({ core }) {
  const { api } = core;
  const ok = core.constant('SD_STATUS_OK');
  const invalid = core.constant('SD_STATUS_INVALID_ARGUMENT');
  for (const [create, generate] of /** @type {const} */ ([
    ['sd_img_gen_opt_create', 'sd_generate_image'],
    ['sd_vid_gen_opt_create', 'sd_generate_video'],
  ])) {
    const options = await api[create]();
    /** @type {AllocatedPtr<CPointer<CSdResultT>>} */
    const output = core.allocPointer();
    try {
      for (const [key, value] of /** @type {const} */ ([
        ['seed', 9007199254741009n], ['width', 1024n],
        ['vae_tiling.tile_size_w', 320n], ['vae_tiling.tile_size_h', 192n],
      ])) {
        const name = core.utf8(key);
        try {
          if (await api.sd_opt_set_int(options, name, value) !== ok) {
            throw Error(`${create} rejected ${key}`);
          }
        } finally {
          core.free(name);
        }
      }
      // The null context must reject before any model or backend allocation.
      core.bytes(output, core.pointerBytes).fill(0xa5);
      if (await api[generate](0n, options, output) !== invalid || core.readPointer(output) !== 0n ||
          !core.readUtf8(await api.sd_get_last_error()) || await api[generate](0n, options, 0n) !== invalid) {
        throw Error(`${generate} failed to report its error or clear caller-owned result storage`);
      }
      await api.sd_result_free(0n);
    } finally {
      core.free(output);
      await api.sd_opt_free(options);
    }
  }
}

/** @param {{ core: Core, context: Ptr<CSdCtxT> }} input */
async function assertSnapshots({ core, context }) {
  /**
   * @template {'sd_runtime_info_t' | 'sd_memory_info_t' | 'sd_model_info_t'} RecordName
   * @param {RecordName} record
   * @param {(ctx: NullablePtr<CSdCtxT>, out: ReturnType<typeof core.allocRecord<RecordName>> | 0n, size: bigint) => Promise<number>} get
   * @param {(out: ReturnType<typeof core.allocRecord<RecordName>>, size: number) => boolean} valid
   */
  async function verify(record, get, valid) {
    const output = core.allocRecord(record);
    const size = core.recordSize(record);
    try {
      core.bytes(output, size).fill(0xa5);
      if (await get(0n, output, BigInt(size)) !== 0 ||
          await get(context, output, BigInt(size - 1)) !== 0 ||
          core.bytes(output, size).some(byte => byte !== 0xa5) ||
          await get(0n, 0n, 0n) !== 0) {
        throw Error(`${record} accepted an invalid query or changed caller storage`);
      }
      if (await get(context, output, BigInt(size)) !== 1 || !valid(output, size)) {
        throw Error(`${record} returned an incompatible snapshot`);
      }
    } finally {
      core.free(output);
    }
  }
  await verify('sd_runtime_info_t', core.api.sd_ctx_get_runtime_info, (output, size) =>
    core.constant('SD_RUNTIME_INFO_VERSION') === 2 &&
    core.getField('sd_runtime_info_t', output, 'version') === 2 &&
    core.getField('sd_runtime_info_t', output, 'struct_size') === size);
  await verify('sd_memory_info_t', core.api.sd_ctx_get_memory_info, (output, size) =>
    core.constant('SD_MEMORY_INFO_VERSION') === 1 &&
    core.getField('sd_memory_info_t', output, 'version') === 1 &&
    core.getField('sd_memory_info_t', output, 'struct_size') === size);
  await verify('sd_model_info_t', core.api.sd_ctx_get_model_info, (output, size) =>
    core.constant('SD_MODEL_INFO_VERSION') === 1 &&
    core.getField('sd_model_info_t', output, 'version') === 1 &&
    core.getField('sd_model_info_t', output, 'struct_size') === size);
}

/** @param {{ core: Core, callSync: CallSync, context: Ptr<CSdCtxT> }} input */
async function assertDglProgress({ core, callSync, context }) {
  const { api } = core;
  const ok = core.constant('SD_STATUS_OK');
  const dgl = await api.sd_ctx_get_dgl_ctx(context);
  const source = core.utf8('fn main(input) { return input }');
  const name = core.utf8('input');
  const input = core.allocRecord('sd_dgl_input_t');
  const value = core.fieldAddress('sd_dgl_input_t', input, 'value');
  const payload = core.alloc(8);
  /** @type {AllocationPointer} */
  const shape = core.alloc(24);
  /** @type {NullablePtr<CSdTensorT>} */
  let frame = 0n;
  /** @type {AllocatedPtr<CPointer<CSdDglResultT>>} */
  const output = core.allocPointer();
  const options = core.allocRecord('sd_progress_options_t');
  const mode = core.utf8('proj');
  /** @type {NullablePtr<CSdTensorT>} */
  let tensor = 0n;
  /** @type {NullablePtr<CSdTensorT>} */
  let callbackTensor = 0n;
  /** @type {NullablePtr<CSdTensorT>} */
  let retained = 0n;
  let callbackError;
  let events = 0;

  // Pass embedded NULs through the nested union and reuse its fields as the
  // output slots to exercise the compiler-derived pointer and size_t layouts.
  async function checkByteInput() {
    const bytes = core.fieldAddress('sd_dgl_input_t.value', value, 'bytes');
    const fields = 'sd_dgl_input_t.value.bytes';
    core.bytes(payload, 3).set([65, 0, 255]);
    core.setField('sd_dgl_input_t', input, 'kind', core.constant('SD_DGL_INPUT_BYTES'));
    core.setField(fields, bytes, 'data', payload);
    core.setField(fields, bytes, 'size', 3n);
    if (await api.sd_dgl_run(dgl, source, input, 1n, output) !== ok) {
      throw Error('DGL byte input binding failed');
    }
    const result = core.readPointer(output);
    try {
      core.bytes(payload, 3).fill(0);
      core.setField(fields, bytes, 'data', 0n);
      core.setField(fields, bytes, 'size', 0n);
      const root = await api.sd_dgl_result_root(result);
      if (await api.sd_dgl_value_get_bytes(root, core.fieldAddress(fields, bytes, 'data'), core.fieldAddress(fields, bytes, 'size')) !== ok ||
          core.getField(fields, bytes, 'size') !== 3n) {
        throw Error('DGL byte result length mismatch');
      }
      const data = core.getField(fields, bytes, 'data');
      if (!data || core.copyBytes(data, 3).join(',') !== '65,0,255') {
        throw Error('DGL failed to copy binary input');
      }
    } finally {
      await api.sd_dgl_result_free(result);
    }
  }

  const callback = core.addCallback('sd_generation_progress_cb_t', (progress, data) => {
    try {
      if (!core.busy || !progress || data !== payload ||
          core.readUtf8(core.getField('sd_generation_progress_t', progress, 'stage')) !== 'executing' ||
          core.getField('sd_generation_progress_t', progress, 'completed') !== 0n ||
          core.getField('sd_generation_progress_t', progress, 'total') !== 0n ||
          core.getField('sd_generation_progress_t', progress, 'stage_data') !== 0n) {
        throw Error('Unexpected synchronous DGL progress event');
      }
      events++;
      // Exercise the same access pattern as a borrowed sampling frame while
      // the DGL call owns the ordinary API gate, without requiring weights.
      const pixels = callSync({ name: 'sd_tensor_data', args: [frame] });
      if (!pixels || callSync({ name: 'sd_tensor_type', args: [frame] }) !== core.constant('SD_TENSOR_U8') ||
          callSync({ name: 'sd_tensor_rank', args: [frame] }) !== 3n ||
          [3n, 2n, 1n].some((dim, axis) => callSync({ name: 'sd_tensor_dim', args: [frame, BigInt(axis)] }) !== dim) ||
          callSync({ name: 'sd_tensor_byte_size', args: [frame] }) !== 6n ||
          core.module.HEAPU8.subarray(Number(pixels), Number(pixels) + 6).join(',') !== '1,2,3,4,5,6') {
        throw Error('In-callback tensor inspection failed');
      }
      if (!tensor || callbackTensor || callSync({ name: 'sd_tensor_retain', args: [tensor] }) !== tensor) {
        throw Error('In-callback tensor retention failed');
      }
      callbackTensor = tensor;
      if (callSync({ name: 'sd_dgl_ctx_cancel', args: [dgl] }) !== ok) {
        throw Error('In-callback DGL cancellation failed');
      }
    } catch (error) {
      // Do not throw through the Wasm callback boundary.
      callbackError = error;
    }
  });
  try {
    const preview = core.fieldAddress('sd_progress_options_t', options, 'preview');
    core.setField('sd_preview_options_t', preview, 'mode', mode);
    core.setField('sd_preview_options_t', preview, 'interval', 2);
    core.setField('sd_preview_options_t', preview, 'denoised', 1);
    if (await api.sd_ctx_set_progress_callback(context, callback, payload, options) !== ok) {
      throw Error('Progress registration failed');
    }

    const dimensions = new DataView(core.module.HEAPU8.buffer, Number(shape), 24);
    [3n, 2n, 1n].forEach((dim, axis) => dimensions.setBigInt64(axis * 8, dim, true));
    core.bytes(payload, 6).set([1, 2, 3, 4, 5, 6]);
    frame = await api.sd_tensor_create(core.constant('SD_TENSOR_U8'), 3n, /** @type {AllocatedPtr<CInt64>} */ (shape), payload, 6n);
    if (!frame) {
      throw Error('Preview tensor creation failed');
    }
    // A rank-zero tensor tests exact i64 storage and ownership without model weights.
    const scalar = 9007199254741009n;
    new DataView(core.module.HEAPU8.buffer, Number(payload), 8).setBigInt64(0, scalar, true);
    tensor = await api.sd_tensor_create(core.constant('SD_TENSOR_I64'), 0n, 0n, payload, 8n);
    core.bytes(payload, 8).fill(0);
    core.setField('sd_dgl_input_t', input, 'name', name);
    core.setField('sd_dgl_input_t', input, 'kind', core.constant('SD_DGL_INPUT_TENSOR'));
    core.setField('sd_dgl_input_t.value', value, 'tensor', tensor);
    if (!tensor || await api.sd_dgl_check_inputs(source, input, 1n) !== ok) {
      throw Error('DGL input binding failed');
    }

    core.bytes(output, core.pointerBytes).fill(0xa5);
    const status = await api.sd_dgl_run(dgl, source, input, 1n, output);
    if (callbackError) {
      throw callbackError;
    }
    if (events !== 1 || status !== core.constant('SD_STATUS_CANCELLED') || core.readPointer(output) !== 0n) {
      throw Error('Cancelled DGL execution published a result or lost its callback');
    }
    // Reuse the input with only the reference acquired inside the callback.
    await api.sd_tensor_free(tensor);
    tensor = 0n;
    if (await api.sd_ctx_set_progress_callback(context, 0n, 0n, 0n) !== ok ||
        await api.sd_dgl_run(dgl, source, input, 1n, output) !== ok) {
      throw Error('DGL context failed to recover after cancellation');
    }
    const result = core.readPointer(output);
    try {
      await api.sd_tensor_free(callbackTensor);
      callbackTensor = 0n;
      const root = await api.sd_dgl_result_root(result);
      if (callbackError || events !== 1 || await api.sd_dgl_value_kind(root) !== core.constant('SD_DGL_VALUE_TENSOR')) {
        throw Error('DGL callback unregistration or tensor result failed');
      }
      const borrowed = await api.sd_dgl_value_tensor(root);
      retained = await api.sd_tensor_retain(borrowed);
    } finally {
      await api.sd_dgl_result_free(result);
    }
    if (!retained || await api.sd_tensor_type(retained) !== core.constant('SD_TENSOR_I64') ||
        await api.sd_tensor_rank(retained) !== 0n || await api.sd_tensor_byte_size(retained) !== 8n) {
      throw Error('Retained DGL tensor type or shape mismatch');
    }
    const data = await api.sd_tensor_data(retained);
    if (!data || new DataView(core.copyBytes(data, 8n).buffer).getBigInt64(0, true) !== scalar) {
      throw Error('Retained DGL tensor bytes changed after result release');
    }
    await checkByteInput();
  } finally {
    await api.sd_ctx_set_progress_callback(context, 0n, 0n, 0n);
    core.removeCallback(callback);
    await api.sd_tensor_free(retained);
    await api.sd_tensor_free(callbackTensor);
    await api.sd_tensor_free(tensor);
    await api.sd_tensor_free(frame);
    for (const pointer of [mode, options, output, shape, payload, input, name, source]) {
      core.free(pointer);
    }
  }
}

/** @param {{ core: Core, callSync: CallSync }} input */
export async function assertPublicImageApi({ core, callSync }) {
  await assertGenerationOptions({ core });
  const { api } = core;
  const ok = core.constant('SD_STATUS_OK');
  const key = core.utf8('webgpu_bf16_type');
  const threads = core.utf8('n_threads');
  /** @type {AllocatedPtr<CPointer<CSdCtxT>>} */
  const output = core.allocPointer();
  const runtime = core.allocRecord('sd_runtime_info_t');
  const options = await api.sd_ctx_opt_create();
  try {
    if (await api.sd_browser_bf16_retention_version() !== 1 ||
        await api.sd_opt_set_int(options, threads, 1n) !== ok) {
      throw Error('Missing BF16 retention or single-thread option');
    }
    for (const [value, expected] of /** @type {const} */ ([['', 'SD_TYPE_F32'], ['f16', 'SD_TYPE_F16'], ['bf16', 'SD_TYPE_BF16']])) {
      if (value) {
        const type = core.utf8(value);
        try {
          if (await api.sd_opt_set_string(options, key, type) !== ok) {
            throw Error(`Rejected WebGPU BF16 parameter type ${value}`);
          }
        } finally {
          core.free(type);
        }
      }
      const status = await api.sd_ctx_create(options, output);
      const context = core.readPointer(output);
      if (status !== ok || !context) {
        throw Error('Model-free context creation failed');
      }
      try {
        if (await api.sd_opt_unset(options, key) !== ok ||
            await api.sd_ctx_get_runtime_info(context, runtime, BigInt(core.recordSize('sd_runtime_info_t'))) !== 1 ||
            core.getField('sd_runtime_info_t', runtime, 'n_threads') !== 1 ||
            core.getField('sd_runtime_info_t', runtime, 'webgpu_bf16_type') !== core.constant(expected)) {
          throw Error(`Context did not preserve its own copy of ${expected}`);
        }
        if (!value) {
          await assertSnapshots({ core, context });
          await assertDglProgress({ core, callSync, context });
        }
      } finally {
        await api.sd_ctx_free(context);
      }
    }
  } finally {
    await api.sd_opt_free(options);
    core.free(runtime);
    core.free(output);
    core.free(threads);
    core.free(key);
  }
}
