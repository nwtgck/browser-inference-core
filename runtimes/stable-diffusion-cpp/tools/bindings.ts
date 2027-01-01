import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { runBindingsCli } from '#tools/abi/cli';
import { generateBindings, type BindingPolicy } from '#tools/abi/generate';

export const bindingPolicy: BindingPolicy = {
  runtime: 'stable-diffusion-cpp',
  astScope: undefined,
  publicFunction: ({ entry: { node, namespaces }, translationUnit: unit }) => !namespaces.length && node.kind === 'FunctionDecl' && !node.name?.startsWith('__') && !node.name?.startsWith('sdc_test_') && (!node.mangledName || node.mangledName === node.name)
    && (/^(?:ggml|gguf)_/u.test(node.name ?? '') || node.loc?.includedFrom?.file === unit),
  exclusions: {
    ggml_threadpool_get_n_threads: 'declared by upstream but not implemented in the pinned source set',
    ggml_fopen: 'FILE lifetime is outside the browser core',
    gguf_init_from_file_ptr: 'FILE ownership is outside the browser core',
  },
  // On quantized CPU rows, ADD requires equal shapes. ADD1 accepts a single
  // F32 scalar without materializing a full-size second input.
  acceptedDeprecated: ['ggml_add1', 'ggml_add1_inplace'],
  synchronous: [
    'sd_bicore_set_buffer_callback_v1', 'sd_cancel_generation', 'sd_dgl_ctx_cancel',
    // Inspect a borrowed frame while the progress callback still owns its lifetime.
    'sd_tensor_retain', 'sd_tensor_type', 'sd_tensor_rank', 'sd_tensor_dim', 'sd_tensor_byte_size', 'sd_tensor_data',
  ],
};

export function generateRuntimeBindings({ request }: { request: Omit<Parameters<typeof generateBindings>[0], 'policy'> }) {
  return generateBindings({ ...request, policy: bindingPolicy });
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  await runBindingsCli({ policy: bindingPolicy });
}
