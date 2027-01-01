// Real-Wasm ABI checks, test-variant model I/O and optional CPU synthetic graphs.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createAbiCaller } from '../../../runtimes/stable-diffusion-cpp/host/abi.mjs';
import { attachCore } from '../../../runtimes/stable-diffusion-cpp/host/bindings.mjs';
import { runArithmeticProbes } from './arithmetic-probes.mjs';
import { mountReadOnlyFile } from '../../../runtimes/stable-diffusion-cpp/host/read-only-file.mjs';
import { runModelIoProbes } from './model-io-probes.mjs';
import { assertModuleSurface, assertPublicGguf, assertPublicImageApi } from './core-contract.mjs';

const [directory, suspension, pointerWidth, ...extra] = process.argv.slice(2);
const arithmeticEnabled = extra.length === 1 && extra[0] === '--arithmetic';
if (!directory || !['direct', 'jspi', 'asyncify'].includes(suspension) ||
    !['4', '8'].includes(pointerWidth) || (extra.length && !arithmeticEnabled)) {
  throw new TypeError('Usage: node node-core-contract.mjs <build-directory> <direct|jspi|asyncify> <4|8> [--arithmetic]');
}
{
  // Every CPU contract must reject attempts to discover or initialize WebGPU.
  const navigator = globalThis.navigator ?? {};
  Object.defineProperty(navigator, 'gpu', {
    get() {
      throw Error('Node CPU contracts must not access the GPU API');
    },
  });
  if (!globalThis.navigator) {
    Object.defineProperty(globalThis, 'navigator', { value: navigator });
  }
}
const build = path.resolve(directory);
const { default: schema } = await import(pathToFileURL(path.join(build, 'generated/schema.mjs')).href);
const { createLowLevelFunctions, callbackNames } = await import(pathToFileURL(path.join(build, 'generated/functions.mjs')).href);
const { default: createCore } = await import(pathToFileURL(path.join(build, 'runtime/core.mjs')).href);
const wasmBinary = new Uint8Array(await readFile(path.join(build, 'runtime/core.wasm')));
const module = await createCore({ wasmBinary, print: line => console.error(line) });
assert.equal(schema.abiVersion, 3);
assert.match(schema.schemaSha256, /^[0-9a-f]{64}$/);
assertModuleSurface({ module });
const core = attachCore(module, schema, { suspension, createApi: createLowLevelFunctions, callbackNames });
const { callSync } = createAbiCaller({ module, schema, suspension, gate: undefined });
assert.equal(core.pointerBytes, Number(pointerWidth));
const checks = ['ABI, schema fingerprint and pointer width'];
await assertPublicGguf({ core });
checks.push('public GGML type/version queries, BF16 by-value records and the GGUF v3 buffer bridge');
const retentionVersion = schema.functions.find(item => item.name === 'sd_browser_bf16_retention_version');
assert.ok(retentionVersion);
assert.equal(retentionVersion.returnType, 'uint32_t');
assert.equal(retentionVersion.returnKind, 'unsigned');
assert.deepEqual(retentionVersion.parameters, []);
assert.equal(core.constant('SD_TYPE_BF16'), 30);
await assertPublicImageApi({ core, callSync });
checks.push(
  'opaque image and video options, pixel tile fields, i64 seed, null-context result reset and null free',
  'BF16 retention version 1, default F32 and explicit F16/BF16 settings in independent context snapshots',
  'idle snapshot versions and failure atomicity',
  'model-free DGL tensor ownership, binary input copying, progress registration, synchronous cancellation and recovery',
);

const progress = core.allocRecord('sd_generation_progress_t');
try {
  const completed = (1n << 53n) + 1n;
  core.setField('sd_generation_progress_t', progress, 'completed', completed);
  core.setField('sd_generation_progress_t', progress, 'total', 0n);
  assert.equal(core.getField('sd_generation_progress_t', progress, 'completed'), completed);
  assert.equal(core.getField('sd_generation_progress_t', progress, 'total'), 0n);
  core.setField('sd_generation_progress_t', progress, 'completed', -1n);
  assert.equal(core.getField('sd_generation_progress_t', progress, 'completed'), -1n);
  assert.throws(() => core.setField('sd_generation_progress_t', progress, 'total', 1n << 63n), RangeError);
  assert.equal(await core.api.sd_ctx_set_progress_callback(0n, 0n, 0n, 0n), core.constant('SD_STATUS_INVALID_ARGUMENT'));
  checks.push('generation progress: exact signed i64 fields and null-context callback setter');
} finally {
  core.free(progress);
}

const testVariant = arithmeticEnabled || typeof module._sdc_test_callbacks === 'function';
if (testVariant) {
  // The browser runtime has no output thread. A request for queued logging
  // must still deliver synchronously while the callback is registered.
  const logs = [];
  const log = core.addCallback('sd_log_cb_t', (level, message, data) => {
    logs.push({ level, text: core.readUtf8(message), data });
  });
  try {
    await core.api.sd_set_log_callback(log, 17n, 1);
    module._sdc_test_callbacks();
    assert.equal(logs.length, 1);
    assert.equal(logs[0].level, core.constant('SD_LOG_INFO'));
    assert.equal(logs[0].data, 17n);
    assert.match(logs[0].text, /native callback probe/u);
    await core.api.sd_set_log_callback(0n, 0n, 0);
    module._sdc_test_callbacks();
    assert.equal(logs.length, 1);
    checks.push('synchronous log delivery on single-thread Wasm with queued delivery requested');
  } finally {
    await core.api.sd_set_log_callback(0n, 0n, 0);
    core.removeCallback(log);
  }
}

const modelIo = testVariant ? runModelIoProbes({ core, mountReadOnlyFile, native: true }) : undefined;
if (testVariant) {
  checks.push(
    'GGUF v2/v3 sparse offsets and tensor values up to 8 GiB',
    'safetensors sparse offsets and DGL tensor reads up to 20 GiB',
    'extensionless safetensors detection and rejection of malformed headers without scanning the file',
    'complete GGUF groups from either shard and rejection of incomplete groups',
    'GGUF original shapes, malformed metadata rejection and CPU matrix arithmetic',
  );
}

const arithmetic = arithmeticEnabled
  ? await runArithmeticProbes({ module, core, backendNames: ['CPU'] }) : undefined;
if (arithmeticEnabled) {
  checks.push('shared smoke runner: graph walk, Qwen timestep, all six BF16 weight cases, convolution bias and bounded graph/cache arithmetic');
}

console.log(JSON.stringify({
  passed: true,
  suspension,
  pointerBytes: core.pointerBytes,
  schemaSha256: schema.schemaSha256,
  wasmSha256: createHash('sha256').update(wasmBinary).digest('hex'),
  checks,
  modelIo,
  arithmetic,
  scope: 'Node real-Wasm CPU-only ABI and model-free DGL' +
    (testVariant ? ', sparse file and synthetic tensor contracts' : ' contracts') +
    (arithmeticEnabled ? ' with synthetic graphs' : '') +
    '. No browser, GPU API access or trained-model inference.',
}, null, 2));
