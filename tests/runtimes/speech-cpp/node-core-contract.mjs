// Packaged Wasm interop with a mocked adapter. No browser, real GPU or model weights.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { checkSpeechStartup } from './startup-contract.mjs';

const [directory, ...extra] = process.argv.slice(2);
if (!directory || extra.length) {
  throw new TypeError('Usage: node --experimental-wasm-jspi node-core-contract.mjs <speech-runtime-package>');
}
if (typeof WebAssembly.Suspending !== 'function' || typeof WebAssembly.promising !== 'function') {
  throw new Error('Speech JSPI checks require a Node runtime with WebAssembly.Suspending and WebAssembly.promising');
}
const navigator = globalThis.navigator ?? {};
Object.defineProperty(navigator, 'gpu', {
  get() {
    throw Error('Node speech ABI checks must not access the GPU API');
  },
});
if (!globalThis.navigator) {
  Object.defineProperty(globalThis, 'navigator', { value: navigator });
}
const root = path.resolve(directory);
const { attachCore, schema, fromNativePointer, toNativePointer, mountReadOnlyFile } = await import(pathToFileURL(path.join(root, 'host/index.mjs')).href);
const { default: createModule } = await import(pathToFileURL(path.join(root, 'profiles/webgpu-wasm32-jspi/test/core.mjs')).href);
const wasmBinary = new Uint8Array(await readFile(path.join(root, 'profiles/webgpu-wasm32-jspi/test/core.wasm')));
const module = await createModule({ wasmBinary });
const core = attachCore(module, schema, { suspension: 'jspi' });
const startup = await checkSpeechStartup({ core, pointerBytes: 4 });
const checks = ['packaged module, schema fingerprint, wasm32 pointers and upstream API version'];

// File-producing calls leave their output in the module's virtual filesystem.
const files = module.FS;
files.mkdirTree('/speech-output');
const bytes = new Uint8Array([0, 255, 128, 64]);
files.writeFile('/speech-output/data', bytes);
assert.ok(files.readdir('/speech-output').includes('data'));
assert.equal(files.stat('/speech-output/data').size, bytes.length);
assert.deepEqual(files.readFile('/speech-output/data'), bytes);
files.writeFile('/speech-output/data', 'résumé');
assert.equal(files.readFile('/speech-output/data', { encoding: 'utf8' }), 'résumé');
files.unlink('/speech-output/data');
files.rmdir('/speech-output');
checks.push('binary and UTF-8 output files in the module filesystem');

// Initialize both factories before either enumerates devices. A global
// navigator override would send the first request to the second owner.
{
  const browserRoot = path.join(root, 'profiles/webgpu-wasm32-jspi/browser');
  const { default: createBrowserModule } = await import(pathToFileURL(path.join(browserRoot, 'core.mjs')).href);
  const binary = new Uint8Array(await readFile(path.join(browserRoot, 'core.wasm')));
  const requests = new Set();
  const open = async ({ owner }) => {
    const hostNavigator = {
      gpu: {
        async requestAdapter() {
          requests.add(owner);
          return null;
        },
      },
    };
    const instance = await createBrowserModule({ wasmBinary: binary, hostNavigator, printErr() {} });
    return attachCore(instance, schema, { suspension: 'jspi' });
  };
  const first = await open({ owner: 'first' });
  const second = await open({ owner: 'second' });
  await first.api.speech_device_count();
  assert.deepEqual([...requests], ['first']);
  requests.clear();
  await second.api.speech_device_count();
  assert.deepEqual([...requests], ['second']);
  checks.push('independent WebGPU acquisition for concurrent speech modules with mocked adapters');
}

const output = core.allocPointer();
let params = 0n;
try {
  assert.equal(core.readPointer(output), 0n);
  assert.equal(await core.api.speech_load_params_new(output), core.constant('SPEECH_OK'));
  params = core.readPointer(output);
  assert.notEqual(params, 0n);
  assert.equal(await core.api.speech_load_params_set_threads(params, 1), core.constant('SPEECH_OK'));
  for (const threads of [0, 2]) {
    assert.equal(await core.api.speech_load_params_set_threads(params, threads), core.constant('SPEECH_ERROR_INVALID_ARGUMENT'));
    assert.equal(core.readUtf8(await core.api.speech_last_error_option()), 'threads');
    assert.match(core.readUtf8(await core.api.speech_last_error()), /threads/u);
  }
  checks.push('opaque load-parameter allocation, single-thread Wasm limits and synchronous error access');
  core.bytes(output, core.pointerBytes).fill(0xa5);
  assert.equal(await core.api.speech_dialogue_start(0n, 24000, 0n, 0n, output), core.constant('SPEECH_ERROR_INVALID_ARGUMENT'));
  assert.equal(core.readPointer(output), 0n);
  await core.api.speech_dialogue_free(0n);
  await core.api.speech_request_cancel(0n);
  assert.equal(module._speech_request_cancel(0), undefined);
  assert.equal(typeof await core.api.speech_option_count(), 'bigint');
  checks.push('Haru dialogue null-request rejection resets caller output; null release and cancellation');
  core.bytes(output, core.pointerBytes).fill(0xa5);
  assert.equal(await core.api.speech_transcription_start(0n, 16000, output), core.constant('SPEECH_ERROR_INVALID_ARGUMENT'));
  assert.equal(core.readPointer(output), 0n);
  assert.equal(await core.api.speech_transcription_text(0n), 0n);
  assert.equal(await core.api.speech_transcription_result(0n), 0n);
  await core.api.speech_transcription_free(0n);
  assert.equal(await core.api.speech_detection_ending(0n, 0n), 0);
  checks.push('streaming transcription clears failed outputs and returns null borrowed pointers, detection reports no end');
  core.bytes(output, core.pointerBytes).fill(0xa5);
  assert.equal(await core.api.speech_turn_start(0n, 0n, 0n, output), core.constant('SPEECH_ERROR_INVALID_ARGUMENT'));
  assert.equal(core.readPointer(output), 0n);
  await core.api.speech_turn_free(0n);
  assert.equal(await core.api.speech_option_type(core.constant('SPEECH_OPT_BEAM_SIZE')), core.constant('SPEECH_TYPE_INT'));
  checks.push('turn-taking failure clears the output handle and recognition exposes an integer beam size');
} finally {
  if (params !== 0n) {
    await core.api.speech_load_params_free(params);
  }
  core.free(output);
}

assert.equal(module._spc_test_gguf_large_file(), 0);
checks.push('real GGUF parser preserves metadata-only tensor offsets above 4 GiB and rejects invalid native blob/range sizes');

// GGUF v3, no tensors. Only a registered family reaches the layout check
// that reports the file's required release. No weights or device are needed.
function futureModelHeader({ architecture, requires }) {
  const data = Buffer.alloc(256);
  let offset = data.write('GGUF');
  offset = data.writeUInt32LE(3, offset);
  offset = data.writeBigUInt64LE(0n, offset);
  offset = data.writeBigUInt64LE(3n, offset);
  function writeString({ value }) {
    offset = data.writeBigUInt64LE(BigInt(Buffer.byteLength(value)), offset);
    offset += data.write(value, offset);
  }
  writeString({ value: 'general.architecture' });
  offset = data.writeUInt32LE(8, offset); // GGUF_TYPE_STRING
  writeString({ value: architecture });
  writeString({ value: 'speech.layout' });
  offset = data.writeUInt32LE(4, offset); // GGUF_TYPE_UINT32
  offset = data.writeUInt32LE(0xffff_ffff, offset);
  writeString({ value: 'speech.requires' });
  offset = data.writeUInt32LE(8, offset);
  writeString({ value: requires });
  return data.subarray(0, offset);
}

const requires = '99.42.17';
const families = [
  'haru', 'fastconformer', 'kanaria', 'cohere-transcribe', 'qwen3-asr', 'nemotron-transcribe',
  'qwen3-tts', 'irodori-tts', 'drama3', 'silero-vad', 'sortformer', 'semamba',
  'maai-vap', 'zonos3-small-asr', 'zonos3-small-tts', 'chibi-asr-v2',
];
const modelPath = '/models/metadata.gguf';
const filename = core.utf8(modelPath);
const info = core.allocPointer();
try {
  assert.equal(module.UTF8ToString(Number(filename), modelPath.length), modelPath);
  for (const architecture of [...families, 'unknown-family']) {
    const data = futureModelHeader({ architecture, requires });
    const mounted = mountReadOnlyFile(core, modelPath, {
      size: data.length,
      read(destination, offset) {
        destination.set(data.subarray(offset, offset + destination.length));
        return destination.length;
      },
    }, { maxChunkBytes: 64 });
    try {
      core.bytes(info, core.pointerBytes).fill(0xa5);
      assert.equal(await core.api.speech_model_info_open(filename, info), core.constant('SPEECH_ERROR_MODEL_FILE'));
      const message = core.readUtf8(await core.api.speech_last_error());
      assert.equal(message.includes(requires), families.includes(architecture), `${architecture}: ${message}`);
      assert.equal(core.readPointer(info), 0n);
    } finally {
      mounted.remove();
    }
  }
} finally {
  core.free(info);
  core.free(filename);
}
checks.push('compiled model families recognize mounted GGUF headers before rejecting unsupported future layouts');

const callbackData = 0xf000_0042n;
const predictions = [];
const onTurn = core.addCallback('speech_turn_callback', (frame, userData) => {
  const record = 'speech_turn_frame';
  const bins = core.fieldAddress(record, frame, 'p_bins');
  const future = core.fieldAddress(record, frame, 'p_bins_future');
  const heap = new DataView(module.HEAPU8.buffer);
  predictions.push({
    time: core.getField(record, frame, 'time_sec'),
    lastBinA: heap.getFloat32(Number(bins) + 3 * Float32Array.BYTES_PER_ELEMENT, true),
    firstBinB: heap.getFloat32(Number(bins) + 4 * Float32Array.BYTES_PER_ELEMENT, true),
    futureB: heap.getFloat32(Number(future) + Float32Array.BYTES_PER_ELEMENT, true),
    userData,
  });
  return 1;
});
try {
  const pointerBytes = core.pointerBytes;
  assert.equal(module._spc_test_emit_turn_frame(
    toNativePointer({ value: onTurn, pointerBytes }),
    toNativePointer({ value: callbackData, pointerBytes }),
  ), 1);
  assert.deepEqual(predictions, [{ time: 0.08, lastBinA: 0.125, firstBinB: 0.875, futureB: 0.75, userData: callbackData }]);
  checks.push('turn callback reads a borrowed synthetic frame across both rows, preserves user data and returns a stop signal');
} finally {
  core.removeCallback(onTurn);
}

const received = [];
const callback = module.addFunction((level, text, userData) => {
  assert.equal(typeof text, 'number');
  assert.equal(typeof userData, 'number');
  received.push({ level, text: core.readUtf8(fromNativePointer({ value: text, pointerBytes: core.pointerBytes })), userData: fromNativePointer({ value: userData, pointerBytes: core.pointerBytes }) });
}, 'vipp');
try {
  await core.api.speech_log_set(BigInt(callback), callbackData);
  assert.ok(core.schema.testFunctions?.some(fn => fn.name === 'spc_test_emit_log'));
  module._spc_test_emit_log();
  assert.deepEqual(received, [{ level: core.constant('SPEECH_LOG_INFO'), text: 'speech callback probe\n', userData: callbackData }]);
  checks.push('actual upstream log callback routes C to JavaScript with UTF-8 and high-bit wasm32 user data');
} finally {
  await core.api.speech_log_set(0n, 0n);
  module.removeFunction(callback);
}

console.log(JSON.stringify({
  passed: true,
  runtime: 'speech-cpp',
  ...startup,
  schemaSha256: core.schema.schemaSha256,
  checks,
  scope: 'Node real packaged Wasm ABI, opaque ownership, input validation and callback interop; no browser, GPU initialization or trained-model inference',
}, null, 2));
