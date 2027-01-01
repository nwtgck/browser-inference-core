import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { runBindingsCli } from '#tools/abi/cli';
import { generateBindings, type BindingPolicy } from '#tools/abi/generate';

export const bindingPolicy: BindingPolicy = {
  runtime: 'llama-cpp',
  astScope: {
    filters: ['llama_', 'ggml_', 'gguf_', 'mtmd', 'Bicore', 'lcb_', 'bicore_', 'int', 'size_t', 'ptrdiff_t'],
    prefixes: ['llama_', 'ggml_', 'gguf_', 'mtmd_', 'Bicore', 'lcb_', 'bicore_'],
    aliases: ['int8_t', 'int16_t', 'int32_t', 'int64_t', 'uint8_t', 'uint16_t', 'uint32_t', 'uint64_t', 'intptr_t', 'uintptr_t', 'size_t', 'ssize_t', 'ptrdiff_t', 'off_t'],
  },
  publicFunction: ({ entry: { node, namespaces } }) => !namespaces.length && node.kind === 'FunctionDecl' && (/^(?:llama|ggml|gguf|mtmd)_/u.test(node.name ?? '') || ['bicore_file_backed_rows_version', 'bicore_model_file_backed_shard', 'bicore_llama_get_webgpu_memory_v1', 'bicore_llama_get_host_memory_v1', 'bicore_llama_set_context_progress_v1', 'bicore_llama_sequence_removal_v1'].includes(node.name ?? '')) && (!node.mangledName || node.mangledName === node.name),
  exclusions: {
    ggml_threadpool_get_n_threads: 'declared by upstream but not implemented in the pinned source set',
  },
  acceptedDeprecated: [
    // The capabilities record can require a language model. This query works
    // with the projector alone, before the language model has been loaded.
    'mtmd_helper_support_video',
    // Decoder positions can be sequential or include control tokens. They
    // do not always preserve the raw width and height of the token grid.
    'mtmd_image_tokens_get_nx', 'mtmd_image_tokens_get_ny',
    // llama_process takes an extended batch. Keep both directions available
    // for a caller supplying token or embedding arrays through llama_batch.
    'llama_batch_get_one', 'llama_batch_init', 'llama_batch_free', 'llama_encode', 'llama_decode',
    // The replacement getter is private to ggml-impl.h.
    'ggml_flash_attn_ext_has_indexed_bias',
    // Only the original operation lets a graph retain more than one state.
    // ggml_gated_delta_net_ext uses a single slot and supports pending tokens.
    'ggml_gated_delta_net',
  ],
  synchronous: ['ggml_op_desc', 'ggml_backend_buffer_name', 'ggml_backend_buffer_is_host', 'ggml_backend_dev_count', 'ggml_backend_dev_get', 'ggml_backend_dev_name', 'ggml_backend_dev_supports_op', 'bicore_file_backed_rows_version', 'bicore_model_file_backed_shard', 'bicore_llama_get_webgpu_memory_v1', 'bicore_llama_get_host_memory_v1', 'bicore_llama_set_context_progress_v1', 'llama_model_bicore_arch_optimizations', 'llama_model_get_output_column_placement', 'llama_bicore_qwen4_window_capacity', 'llama_bicore_qwen4_ranked_window_capacity'],
  nonSuspending: ['llama_sample_bicore_qwen4_ranked_window'],
};

export function generateRuntimeBindings({ request }: { request: Omit<Parameters<typeof generateBindings>[0], 'policy'> }) {
  return generateBindings({ ...request, policy: bindingPolicy });
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  await runBindingsCli({ policy: bindingPolicy });
}
