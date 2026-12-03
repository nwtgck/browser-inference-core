import test from 'node:test';
import assert from 'node:assert/strict';
import { cp, mkdir, access, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import ts from 'typescript';
import { checkPublicExports } from '#tools/package/public-exports';
import { artifactDirectories } from '#tools/shared/contracts';
import { packageFixture } from './fixtures.test-support.js';

test('generated package exports resolve for browser TypeScript consumers and reject wrong profiles and signatures', async () => {
  await using fixture = await packageFixture();
  const consumer = join(fixture.root, 'consumer');
  await mkdir(join(consumer, 'node_modules'), { recursive: true });
  await cp(fixture.directory, join(consumer, 'node_modules/browser-inference-core'), { recursive: true });
  await assert.rejects(access(join(consumer, 'node_modules/browser-inference-core/runtimes/llama-cpp-browser-core/profiles/webgpu-wasm64-jspi-gpu-profile')));
  await writeFile(join(consumer, 'package.json'), '{"name":"package-type-consumer","type":"module","private":true}');
  function compile({ file, facades, bundler }: { file: string; facades: readonly string[]; bundler: boolean }): readonly ts.Diagnostic[] {
    const program = ts.createProgram([file, ...facades], {
      target: ts.ScriptTarget.ES2023,
      module: bundler ? ts.ModuleKind.ESNext : ts.ModuleKind.NodeNext,
      moduleResolution: bundler ? ts.ModuleResolutionKind.Bundler : ts.ModuleResolutionKind.NodeNext,
      strict: true,
      noEmit: true,
      allowJs: true,
      checkJs: true,
      skipLibCheck: false,
      types: [],
      lib: ['lib.es2023.d.ts', 'lib.dom.d.ts', 'lib.dom.iterable.d.ts'],
    });
    return ts.getPreEmitDiagnostics(program);
  }
  const positive = join(consumer, 'positive.ts');
  await writeFile(positive, `\
import imageCatalog from 'browser-inference-core/stable-diffusion-cpp/api/schema.mjs';
import llamaCatalog from 'browser-inference-core/llama-cpp/api/schema.mjs';
import { createCore, type Core as LlamaCore, type ModuleByProfile, type Profile } from 'browser-inference-core/llama-cpp/host';
import type { CFixtureState, LowLevelFunctions as LlamaFunctions, NullablePtr } from 'browser-inference-core/llama-cpp/api/functions';
import type { ModelGraphNativeExports, Q8DiagnosticFunctions } from 'browser-inference-core/llama-cpp/api/extensions';
import type { Core as ImageCore, CoreModule as ImageModule, ModuleByProfile as ImageModules } from 'browser-inference-core/stable-diffusion-cpp/host';
import type { LowLevelFunctions as ImageFunctions } from 'browser-inference-core/stable-diffusion-cpp/api/functions';
import imageFactory from 'browser-inference-core/stable-diffusion-cpp/profiles/webgpu-wasm32-jspi/browser/core.mjs';
import speechFactory from 'browser-inference-core/speech-cpp/profiles/webgpu-wasm32-jspi/browser/core.mjs';
import { attachCore as attachSpeech, schema as speechCatalog, type Core as SpeechCore, type CoreModule as SpeechModule, type ModuleByProfile as SpeechModules, type FactoryByProfile as SpeechFactories, type CoreFactory as SpeechFactory } from 'browser-inference-core/speech-cpp/host';
import type { LowLevelFunctions as SpeechFunctions } from 'browser-inference-core/speech-cpp/api/functions';
const profile: Profile = 'cpu-wasm32';
void createCore({ profile });
declare const native: ModuleByProfile['cpu-wasm32']['browser'];
const nativeResult: number = native._fixture_version();
const graph: ModelGraphNativeExports = native;
declare const diagnostic: Q8DiagnosticFunctions;
const diagnosticVersion: number = diagnostic.version(1n);
const diagnosticRun: Promise<number> = diagnostic.runV1(1n, 2n, 3n, 4n, 128);
declare const llama: LlamaFunctions;
const llamaResult: Promise<number> = llama.fixture_version();
declare const image: ImageModule;
declare const imageTarget: ImageModules['webgpu-wasm64-jspi']['browser'];
const target: ImageModule = imageTarget;
const imageNativeResult: number = image._sd_browser_bf16_retention_version();
declare const imageFunctions: ImageFunctions;
const imageResult: Promise<number> = imageFunctions.sd_browser_bf16_retention_version();
const catalogs: string[] = [imageCatalog.schemaSha256, llamaCatalog.schemaSha256];
void imageFactory({ locateFile: path => path, print: text => { void text; } });
const typedSpeechFactory: SpeechFactory = speechFactory;
declare const selectedFactory: SpeechFactories['webgpu-wasm32-jspi']['browser'];
const exactFactory: typeof speechFactory = selectedFactory;
void typedSpeechFactory({ locateFile: path => path });
void exactFactory({ printErr: text => { void text; } });
declare const speech: SpeechModule;
declare const speechTarget: SpeechModules['webgpu-wasm32-jspi']['browser'];
const speechModule: SpeechModule = speechTarget;
const speechNativeResult: number = speech._speech_api_version_major();
declare const speechFunctions: SpeechFunctions;
const speechResult: Promise<number> = speechFunctions.speech_api_version_major();
void attachSpeech(speech, speechCatalog, { suspension: 'jspi' });
void speechFactory({ locateFile: path => path });
declare const llamaCore: LlamaCore;
declare const imageCore: ImageCore;
declare const speechCore: SpeechCore;
function owned<Pointer extends bigint>(allocate: () => Pointer, free: (pointer: Pointer) => void) {
  const pointer = allocate();
  return { pointer, release: () => free(pointer) };
}
const llamaStorage = owned(() => llamaCore.utf8('path'), pointer => llamaCore.free(pointer));
const speechStorage = owned(() => speechCore.utf8('path'), pointer => speechCore.free(pointer));
llamaCore.readUtf8(llamaStorage.pointer);
speechCore.readUtf8(speechStorage.pointer);
// @ts-expect-error Generic allocation helpers preserve the originating runtime.
llamaCore.readUtf8(speechStorage.pointer);
llamaStorage.release();
speechStorage.release();
const state = llamaCore.allocRecord('fixture_state');
const options = llamaCore.allocRecord('fixture_options');
const mode = llamaCore.constant('FIXTURE_MODE_ACTIVE');
const imageState = imageCore.allocRecord('fixture_state');
const speechState = speechCore.allocRecord('fixture_state');
const callback = llamaCore.addCallback('fixture_callback', value => value === 0n ? 0 : llamaCore.getField('fixture_state', value, 'mode'));
const nativeState: NullablePtr<CFixtureState> = await llamaCore.api.fixture_state_lookup(state, mode, 1n, callback);
llamaCore.removeCallback(callback);
const slot = llamaCore.allocPointer<CFixtureState>();
llamaCore.writePointer(slot, nativeState);
const stored: NullablePtr<CFixtureState> = llamaCore.readPointer(slot);
llamaCore.free(slot);
llamaCore.setField('fixture_state', state, 'mode', mode);
if (nativeState !== 0n) {
  llamaCore.getField('fixture_state', nativeState, 'mode');
  // @ts-expect-error Native handles use the release operation for their C API.
  llamaCore.free(nativeState);
}
llamaCore.free(state);
void imageCore.api.fixture_state_lookup(imageState, imageCore.constant('FIXTURE_MODE_ACTIVE'), 1n, 0n);
void speechCore.api.fixture_state_lookup(speechState, speechCore.constant('FIXTURE_MODE_ACTIVE'), 1n, 0n);
// @ts-expect-error Callbacks must complete synchronously.
llamaCore.addCallback('fixture_callback', async () => 1);
// @ts-expect-error Registered callbacks belong to their own runtime's table.
imageCore.removeCallback(callback);
// @ts-expect-error Emscripten scalar representations do not erase runtime identity.
void llamaCore.api.fixture_state_lookup(imageState, mode, 1n, 0n);
// @ts-expect-error An enum can share a numeric value with a different enum.
void llamaCore.api.fixture_state_lookup(state, llamaCore.constant('FIXTURE_FLAG_FAST'), 1n, 0n);
// @ts-expect-error An address is not an unsigned 64-bit ticket.
void llamaCore.api.fixture_state_lookup(state, mode, state, 0n);
// @ts-expect-error A data address is not a function-table reference.
void llamaCore.api.fixture_state_lookup(state, mode, 1n, state);
// @ts-expect-error Two records can have a common field name.
llamaCore.getField('fixture_state', options, 'mode');
// @ts-expect-error A native address can be NULL.
llamaCore.getField('fixture_state', nativeState, 'mode');
void [nativeResult, graph, diagnosticVersion, diagnosticRun, llamaResult, target, imageNativeResult, imageResult, catalogs, speechModule, speechNativeResult, speechResult];
`);
  const facades = Object.values(artifactDirectories).map(directory => join(fixture.directory, directory, 'api/functions.mjs'));
  for (const bundler of [false, true]) {
    const diagnostics = compile({ file: positive, facades, bundler });
    assert.equal(diagnostics.length, 0, ts.formatDiagnosticsWithColorAndContext(diagnostics, { getCanonicalFileName: file => file, getCurrentDirectory: () => consumer, getNewLine: () => '\n' }));
  }
  const negative = join(consumer, 'negative.ts');
  await writeFile(negative, `\
import type { Profile } from 'browser-inference-core/llama-cpp/host';
import type { LowLevelFunctions } from 'browser-inference-core/llama-cpp/api/functions';
import type { ModelGraphNativeExports, Q8DiagnosticFunctions } from 'browser-inference-core/llama-cpp/api/extensions';
import imageFactory from 'browser-inference-core/stable-diffusion-cpp/profiles/webgpu-wasm32-jspi/browser/core.mjs';
const unavailable: Profile = 'not-packaged';
declare const api: LowLevelFunctions;
api.nonexistent_function();
api.fixture_version('wrong argument');
const wrongReturn: Promise<bigint> = api.fixture_version();
void imageFactory({ locateFile: 123 });
declare const graph: ModelGraphNativeExports;
graph.absent_extension_function();
declare const diagnostic: Q8DiagnosticFunctions;
diagnostic.version(1);
const wrongDiagnostic: number = diagnostic.runV1(1n, 2n, 3n, 4n, 128);
`);
  const failures = compile({ file: negative, facades: [], bundler: false });
  assert(failures.every(item => item.file?.fileName === negative), ts.formatDiagnosticsWithColorAndContext(failures, { getCanonicalFileName: file => file, getCurrentDirectory: () => consumer, getNewLine: () => '\n' }));
  assert.deepEqual(failures.map(item => item.code).sort(), [2322, 2322, 2322, 2322, 2339, 2339, 2345, 2554].sort());
});

test('publication rejects missing common and profile-specific public declaration bindings', async () => {
  await using fixture = await packageFixture();
  const packageJson = join(fixture.directory, 'package.json');
  const broken = (await readFile(packageJson, 'utf8'))
    .replace('/host/abi.d.ts', '/host/missing.d.ts')
    .replace('*/model-graph-v1.functions.d.ts', '*/missing-graph.functions.d.ts');
  await writeFile(packageJson, broken);
  await assert.rejects(checkPublicExports({ directory: fixture.directory, runtimes: fixture.validated.runtimes }), (error: unknown) => {
    assert.ok(error instanceof Error);
    assert.match(error.message, /Could not find a declaration file for module 'browser-inference-core\/llama-cpp\/host\/abi'/u);
    assert.match(error.message, /Cannot find module 'browser-inference-core\/llama-cpp\/profiles\/cpu-wasm32\/browser\/model-graph-v1.functions'/u);
    return true;
  });
});

test('publication verifies exactly the runtime files exposed by Node import conditions', async () => {
  await using fixture = await packageFixture();
  const packageJson = join(fixture.directory, 'package.json');
  const original = await readFile(packageJson, 'utf8');
  const check = () => checkPublicExports({ directory: fixture.directory, runtimes: fixture.validated.runtimes });
  await check();

  const mutations = [
    {
      original: 'llama-cpp-browser-core/host/index.mjs',
      replacement: 'llama-cpp-browser-core/host/missing.mjs',
      error: /Public runtime import browser-inference-core\/llama-cpp\/host resolved to .*host\/missing\.mjs/u,
    },
    {
      original: 'stable-diffusion-cpp-browser-core/profiles/*/core.mjs',
      replacement: 'stable-diffusion-cpp-browser-core/profiles/webgpu-wasm64-jspi/browser/core.mjs',
      error: /Public runtime import browser-inference-core\/stable-diffusion-cpp\/profiles\/.*\/core\.mjs resolved to .*webgpu-wasm64-jspi\/browser\/core\.mjs/u,
    },
    {
      original: 'llama-cpp-browser-core/profiles/*/core.mjs',
      replacement: 'llama-cpp-browser-core/profiles/*/missing.mjs',
      error: /Public runtime import browser-inference-core\/llama-cpp\/profiles\/.*\/core\.mjs resolved to .*missing\.mjs/u,
    },
    {
      original: 'speech-cpp-browser-core/profiles/*/core.wasm',
      replacement: 'speech-cpp-browser-core/profiles/*/missing.wasm',
      error: /Public runtime import browser-inference-core\/speech-cpp\/profiles\/.*\/core\.wasm resolved to .*missing\.wasm/u,
    },
  ];
  for (const mutation of mutations) {
    await writeFile(packageJson, original.replace(mutation.original, mutation.replacement));
    await assert.rejects(check(), mutation.error);
  }

  await writeFile(packageJson, original);
  await rm(join(fixture.directory, 'runtimes/llama-cpp-browser-core/profiles/cpu-wasm32/browser/core.wasm'));
  await assert.rejects(check(), /Public runtime import browser-inference-core\/llama-cpp\/profiles\/cpu-wasm32\/browser\/core\.wasm is missing its packaged file/u);
});
