import assert from 'node:assert/strict';
import test from 'node:test';
import { copyFile, mkdir, symlink, writeFile } from 'node:fs/promises';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';
import ts from 'typescript';
import { decodeAbiSchema } from '#dto/shared';
import { readJson } from '#tools/shared/json';
import { READ_ENV_BICORE_SPEECH_ABI_SCHEMA } from '#tools/shared/node-env';
import { abiSchemaFingerprint } from '#tools/abi/schema';
import { temporaryDirectory } from '#tests/tools/shared/fixtures.test-support';

const schemaPath = READ_ENV_BICORE_SPEECH_ABI_SCHEMA();

test('actual speech metadata preserves streaming recognition, dialogue, turn-taking callbacks and cancellation', { skip: schemaPath === undefined }, async () => {
  assert.ok(schemaPath);
  const schema = await readJson({ path: schemaPath, decode: decodeAbiSchema });
  assert.equal(schema.runtime, 'speech-cpp');
  assert.equal(schema.schemaSha256, abiSchemaFingerprint({ schema }));
  const functions = new Map(schema.functions.map(fn => [fn.name, fn]));
  for (const name of [
    'speech_api_version_major', 'speech_api_version_minor', 'speech_load_params_new', 'speech_model_info_open', 'speech_model_load', 'speech_request_new',
    'speech_synthesize', 'speech_transcribe', 'speech_detection_ending',
    'speech_transcription_start', 'speech_transcription_push', 'speech_transcription_end', 'speech_transcription_text', 'speech_transcription_result', 'speech_transcription_free',
    'speech_dialogue_start', 'speech_dialogue_push', 'speech_dialogue_end', 'speech_dialogue_free',
    'speech_turn_start', 'speech_turn_push', 'speech_turn_end', 'speech_turn_free',
  ]) {
    const fn = functions.get(name);
    assert.ok(fn, name);
    assert.ok(schema.exports.includes(fn.export), name);
    assert.equal(fn.bridge, false, name);
  }
  assert.ok(schema.functions.every(fn => fn.name.startsWith('speech_')));
  const observer = functions.get('speech_bicore_set_buffer_callback_v1');
  assert.equal(observer?.bridge, false);
  assert.equal(observer?.export, '_speech_bicore_set_buffer_callback_v1');
  assert.equal(observer?.parameters[0]?.abiType.callback, 'speech_bicore_buffer_callback_v1');
  const buffers = schema.callbacks.find(item => item.name === 'speech_bicore_buffer_callback_v1');
  assert.equal(buffers?.returnKind, 'void');
  assert.deepEqual(buffers?.parameters.map(parameter => parameter.kind), ['u64', 'u64']);
  const dialogue = functions.get('speech_dialogue_start');
  assert.equal(dialogue?.parameters[0]?.kind, 'pointer');
  assert.equal(dialogue?.parameters[2]?.abiType.callback, 'speech_dialogue_callback');
  assert.equal(dialogue?.parameters[4]?.kind, 'pointer');
  const callback = schema.callbacks.find(value => value.name === 'speech_dialogue_callback');
  assert.ok(callback);
  assert.deepEqual(callback.parameters.map(value => value.kind), ['pointer', 'u64', 'pointer', 'pointer']);
  assert.equal(callback.returnKind, 'signed');
  assert.equal(callback.parameters[0]?.abiType.bits, schema.pointerBytes * 8);
  assert.equal(callback.parameters[1]?.abiType.bits, schema.pointerBytes * 8);
  assert.equal(functions.get('speech_turn_start')?.parameters[1]?.abiType.callback, 'speech_turn_callback');
  const turn = schema.callbacks.find(value => value.name === 'speech_turn_callback');
  assert.equal(turn?.returnKind, 'signed');
  assert.deepEqual(turn?.parameters.map(value => value.kind), ['pointer', 'pointer']);
  const frame = schema.records.find(value => value.name === 'speech_turn_frame');
  const bins = frame?.fields.find(value => value.name === 'p_bins');
  assert.deepEqual(bins?.abiType.dimensions, [2, 4]);
  assert.equal(bins?.abiType.element?.abiType.bits, 32);
  assert.equal(functions.get('speech_result_seed')?.abiType.bits, 64);
  for (const name of ['speech_dialogue_push', 'speech_turn_push', 'speech_transcription_push', 'speech_transcription_end', 'speech_synthesize', 'speech_transcribe']) {
    assert.ok(schema.suspendingExports.includes(name), name);
  }
  for (const name of ['speech_request_cancel', 'speech_last_error', 'speech_last_error_option']) {
    assert.ok(schema.callbackMetadata.getters.some(fn => fn.name === name));
    assert.ok(!schema.suspendingExports.includes(name));
  }
  for (const name of ['SPEECH_OK', 'SPEECH_TASK_DIALOGUE', 'SPEECH_TASK_TURN_TAKING', 'SPEECH_OPT_BEAM_SIZE', 'SPEECH_ERROR_INVALID_ARGUMENT', 'SPEECH_API_VERSION_MAJOR', 'SPEECH_API_VERSION_MINOR']) {
    assert.ok(schema.constants.includes(name), name);
  }
  assert.equal(schema.capabilities?.['ggufFileOffsetBits'], 64);
  assert.equal(schema.capabilities?.['callerOwnedRandomAccess'], 1);
});

test('a consumer compiles against the actual generated speech C API declarations', { skip: schemaPath === undefined }, async () => {
  assert.ok(schemaPath);
  await using temporary = await temporaryDirectory();
  const fromPackage = basename(schemaPath) === 'abi.json';
  const packageName = 'speech-cpp-browser-core';
  const packageDirectory = resolve(schemaPath, '../../../..');
  const profileDirectory = relative(packageDirectory, dirname(resolve(schemaPath))).split(sep).join('/');
  if (fromPackage) {
    const modules = join(temporary.root, 'node_modules');
    await mkdir(modules);
    await symlink(packageDirectory, join(modules, packageName), 'junction');
  } else {
    for (const name of ['functions.d.ts', 'core.d.ts', 'module-options.d.ts']) {
      await copyFile(join(dirname(schemaPath), name), join(temporary.root, name));
    }
    await copyFile(join(process.cwd(), 'runtimes/shared/host/abi.d.ts'), join(temporary.root, 'host-abi.d.ts'));
  }
  await writeFile(join(temporary.root, 'package.json'), '{"type":"module"}');
  const actualSchema = await readJson({ path: schemaPath, decode: decodeAbiSchema });
  const nativePointer = actualSchema.pointerBytes === 4 ? 'number' : 'bigint';
  const nativeOne = actualSchema.pointerBytes === 4 ? '1' : '1n';
  const nativeSize = actualSchema.pointerBytes === 4 ? '3200' : '3200n';
  const nativeTable = actualSchema.pointerBytes === 4 ? 'Number(frameCallback)' : 'BigInt(frameCallback)';
  const consumer = join(temporary.root, 'consumer.ts');
  await writeFile(consumer, `\
import type { CArray, CFloat, CQualified, CSpeechDialogue, CSpeechRequest, CSpeechTranscription, CSpeechTurn, LowLevelFunctions, NativeCallbackRegistry, NativeMemory, Ptr } from '${fromPackage ? `${packageName}/api/functions` : './functions.js'}';
import createSpeechCore, { type SpeechModule } from '${fromPackage ? `${packageName}/${profileDirectory}/core.mjs` : './core.js'}';
import { createAbiCaller, type AbiSchema } from '${fromPackage ? `${packageName}/host/abi` : './host-abi.js'}';
declare const api: LowLevelFunctions;
declare const module: SpeechModule;
const files = module.FS;
files.mkdir('/out');
files.mkdirTree('/out/audio');
const filenames: string[] = files.readdir('/out');
const bytes: number = files.stat('/out/voice.gguf').size;
const model: Uint8Array<ArrayBuffer> = files.readFile('/out/voice.gguf');
const text: string = files.readFile('/out/result.txt', { encoding: 'utf8' });
files.writeFile('/out/index.txt', text);
files.writeFile('/out/copy.gguf', model);
files.unlink('/out/copy.gguf');
files.rmdir('/out/audio');
files.rmdir('/out');
// @ts-expect-error Text-mode reads cannot be used as binary model bytes.
const invalidBytes: Uint8Array = files.readFile('/out/voice.gguf', { encoding: 'utf8' });
const scopedModule: Promise<SpeechModule> = createSpeechCore({ hostNavigator: { gpu: {} } });
declare const schema: AbiSchema;
declare const memory: NativeMemory & NativeCallbackRegistry;
const path = memory.utf8('/out');
const decoded: string = module.UTF8ToString(Number(path), 4, false);
memory.free(path);
declare const request: Ptr<CSpeechRequest>;
declare const dialogue: Ptr<CSpeechDialogue>;
declare const samples: Ptr<CFloat>;
const output = memory.allocPointer<CSpeechDialogue>();
const callback = memory.addCallback('speech_dialogue_callback', (_samples, count) => {
  const sampleCount: bigint = count;
  return sampleCount === 0n ? 1 : 0;
});
const start: Promise<number> = api.speech_dialogue_start(request, 24000, callback, 0n, output);
const push: Promise<number> = api.speech_dialogue_push(dialogue, samples, 3200n);
const turnOutput = memory.allocPointer<CSpeechTurn>();
const onTurn = memory.addCallback('speech_turn_callback', (frame) => {
  if (frame === 0n) return 1;
  const time: number = memory.getField('speech_turn_frame', frame, 'time_sec');
  const bins: Ptr<CArray<CArray<CQualified<CFloat, 'const'>, 4>, 2>> = memory.fieldAddress('speech_turn_frame', frame, 'p_bins');
  // @ts-expect-error The prediction is borrowed through a const pointer.
  memory.setField('speech_turn_frame', frame, 'time_sec', time);
  const probabilities: Uint8Array<ArrayBuffer> = memory.copyBytes(bins, 32);
  // @ts-expect-error The backing storage for the predictions is read-only.
  memory.bytes(bins, 32);
  return 0;
});
await api.speech_turn_start(request, onTurn, 0n, turnOutput);
const turn = memory.readPointer(turnOutput);
await api.speech_turn_push(turn, samples, samples, 1280n);
await api.speech_turn_end(turn);
await api.speech_turn_free(turn);
memory.removeCallback(onTurn);
memory.free(turnOutput);
const streamOutput = memory.allocPointer<CSpeechTranscription>();
await api.speech_request_set_int(request, memory.constant('SPEECH_OPT_BEAM_SIZE'), 4n);
await api.speech_request_set_int(request, memory.constant('SPEECH_OPT_RIGHT_CONTEXT_MS'), 160n);
await api.speech_transcription_start(request, 16000, streamOutput);
const stream = memory.readPointer(streamOutput);
await api.speech_transcription_push(stream, samples, 3200n);
memory.readUtf8(await api.speech_transcription_text(stream));
await api.speech_transcription_end(stream);
memory.readUtf8(await api.speech_result_text(await api.speech_transcription_result(stream)));
await api.speech_transcription_free(stream);
memory.free(streamOutput);
const audio = memory.addCallback('speech_audio_callback', (_samples, count) => count === 0n ? 1 : 0);
await api.speech_synthesize(request, audio, 0n);
memory.removeCallback(audio);
const version: Promise<bigint> = api.speech_version();
const cancel: Promise<void> = api.speech_request_cancel(request);
const seed: bigint | Promise<bigint> = module._speech_result_seed(${nativeOne});
const frameCallback = module.addFunction((samples: ${nativePointer}, nSamples: ${nativePointer}, text: ${nativePointer}, userData: ${nativePointer}): number => {
  void [samples, nSamples, text, userData];
  return 0;
}, 'ipppp');
const rawStart: number | Promise<number> = module._speech_dialogue_start(${nativeOne}, 24000, ${nativeTable}, ${nativeOne}, ${nativeOne});
const logCallback = module.addFunction((level: number, text: ${nativePointer}, userData: ${nativePointer}): void => {
  void [level, text, userData];
}, 'vipp');
const rawCancel: void = module._speech_request_cancel(${nativeOne});
const rawPush: number | Promise<number> = module._speech_dialogue_push(${nativeOne}, ${nativeOne}, ${nativeSize});
const caller = createAbiCaller({ module, schema, suspension: 'jspi', gate: undefined });
const syncCancel: number | bigint | void = caller.callSync({ name: 'speech_request_cancel', args: [1n] });
// @ts-expect-error Raw numeric addresses do not carry a C pointer type.
api.speech_dialogue_push(1n, samples, 3200n);
// @ts-expect-error Dialogue and request handles belong to different C types.
api.speech_request_cancel(dialogue);
// @ts-expect-error A dialogue cannot be used as a streaming transcription.
api.speech_transcription_push(dialogue, samples, 3200n);
// @ts-expect-error A dialogue callback cannot consume a turn-taking prediction.
api.speech_turn_start(request, callback, 0n, turnOutput);
// @ts-expect-error Synthesis takes an audio callback without a dialogue text parameter.
api.speech_synthesize(request, callback, 0n);
// @ts-expect-error Raw table indices do not carry the callback prototype.
api.speech_dialogue_start(request, 24000, 2n, 0n, output);
// @ts-expect-error Callback parameters are native scalars, not JavaScript objects.
module.addFunction((_value: { sample: bigint }) => 0, 'ip');
// @ts-expect-error Native callbacks cannot return a Promise.
module.addFunction(() => Promise.resolve(0), 'i');
void [scopedModule, start, push, version, cancel, seed, frameCallback, rawStart, logCallback, rawCancel, rawPush, syncCancel];
`);
  const program = ts.createProgram([consumer], { target: ts.ScriptTarget.ES2023, module: ts.ModuleKind.NodeNext, moduleResolution: ts.ModuleResolutionKind.NodeNext, strict: true, noEmit: true, skipLibCheck: false, types: [], lib: ['lib.es2023.d.ts', 'lib.dom.d.ts'] });
  const diagnostics = ts.getPreEmitDiagnostics(program);
  assert.equal(diagnostics.length, 0, ts.formatDiagnosticsWithColorAndContext(diagnostics, { getCanonicalFileName: file => file, getCurrentDirectory: () => temporary.root, getNewLine: () => '\n' }));
});
