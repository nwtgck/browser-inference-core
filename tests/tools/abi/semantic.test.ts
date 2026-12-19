import assert from 'node:assert/strict';
import { cp, mkdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import { generateBindings } from '#tools/abi/generate';
import { abiSchemaFingerprint, assembleAbiCatalog, renderFunctionTypes, renderSchemaModule } from '#tools/abi/schema';
import { temporaryDirectory } from '#tools/shared/temporary-directory';

test('actual compiler bridge and C declarations drive the published host type contract', async () => {
  await using work = await temporaryDirectory({ prefix: join(tmpdir(), 'bicore-semantic-api-') });
  const fixture = fileURLToPath(new URL('../../../../../tests/tools/abi/fixtures/', import.meta.url));
  const compileRoot = join(work.root, 'compile');
  const native = join(compileRoot, 'runtimes/llama-cpp/native/abi');
  const output = join(work.root, 'generated');
  const translationUnit = join(native, 'metadata.cpp');
  const bridgeUnit = join(native, 'bridge.cpp');
  const compilationDatabase = join(work.root, 'compile_commands.json');
  await mkdir(native, { recursive: true });
  await cp(fixture, native, { recursive: true });
  await writeFile(compilationDatabase, JSON.stringify([translationUnit, bridgeUnit].map(file => ({
    directory: native,
    file,
    arguments: ['clang++-18', '-std=c++17', '-c', file],
  }))));
  const schema = await generateBindings({
    policy: {
      runtime: 'llama-cpp',
      astScope: undefined,
      publicFunction: ({ entry: { node, namespaces } }) => namespaces.length === 0 && node.kind === 'FunctionDecl' && node.name?.startsWith('ggml_fixture_') === true,
      exclusions: {},
      acceptedDeprecated: [],
      synchronous: ['ggml_fixture_getter'],
      nonSuspending: ['ggml_fixture_i32'],
    },
    compileRoot,
    compilationDatabase,
    translationUnit,
    bridgeUnit,
    output,
    runtimeDirectory: undefined,
  });
  assert.ok(!schema.suspendingExports.includes('ggml_fixture_i32'));
  assert.ok(!schema.callbackMetadata.getters.some(({ name }) => name === 'ggml_fixture_i32'));
  await writeFile(join(output, 'package.json'), '{"type":"module"}\n');
  const consumer = join(output, 'consumer.mts');
  await writeFile(consumer, `\
import type { CArray, CInt, CUInt16, NativeCallbackRegistry, NativeMemory, LowLevelFunctions, Ptr } from './functions.js';
declare const core: NativeMemory & NativeCallbackRegistry & { api: LowLevelFunctions };
declare const callbackName: 'ggml_fixture_callback' | 'ggml_fixture_pointer_callback';
const record = core.allocRecord('ggml_fixture_record');
await core.api.ggml_fixture_record_default(record);
await core.api.ggml_fixture_record_sum(record);
const values: Ptr<CArray<CUInt16, 3>> = core.fieldAddress('ggml_fixture_record', record, 'values');
const active: number = core.getField('ggml_fixture_record', record, 'active');
await core.api.ggml_fixture_enum(core.constant('GGML_FIXTURE_NEGATIVE'));
const callback = core.addCallback('ggml_fixture_callback', value => value + active);
await core.api.ggml_fixture_callback_call(callback, 42);
core.removeCallback(callback);
const pointerCallback = core.addCallback('ggml_fixture_pointer_callback', value => value);
await core.api.ggml_fixture_pointer_callback_call(pointerCallback, record);
const slot = core.allocPointer<CInt>();
core.writePointer(slot, 0n);
core.readPointer(slot);
// @ts-expect-error Output storage for a by-value return cannot be null.
await core.api.ggml_fixture_record_default(0n);
// @ts-expect-error A field address is not the record's starting C object.
await core.api.ggml_fixture_record_sum(values);
// @ts-expect-error An enum requires a value from that enum.
await core.api.ggml_fixture_enum(-3);
// @ts-expect-error Table indices cannot be passed as pointer-sized integers.
await core.api.ggml_fixture_size(callback);
// @ts-expect-error A data pointer cannot be used as a C callback.
await core.api.ggml_fixture_callback_call(record, 42);
// @ts-expect-error The C callback returns an integer synchronously.
core.addCallback('ggml_fixture_callback', async value => value);
// @ts-expect-error A name chosen dynamically must be narrowed to the matching signature.
core.addCallback(callbackName, (value: number) => value);
// @ts-expect-error The C callback prototypes are distinct.
await core.api.ggml_fixture_callback_call(pointerCallback, 42);
// @ts-expect-error An arbitrary bigint cannot be dereferenced as a pointer.
await core.api.ggml_fixture_pointer(10n);
`);
  const program = ts.createProgram([consumer, join(output, 'functions.mjs')], {
    allowJs: true,
    checkJs: true,
    strict: true,
    exactOptionalPropertyTypes: true,
    noEmit: true,
    target: ts.ScriptTarget.ES2023,
    module: ts.ModuleKind.NodeNext,
    types: [],
  });
  const diagnostics = ts.getPreEmitDiagnostics(program);
  assert.equal(diagnostics.length, 0, ts.formatDiagnosticsWithColorAndContext(diagnostics, {
    getCanonicalFileName: file => file,
    getCurrentDirectory: () => work.root,
    getNewLine: () => '\n',
  }));

  const assemble = ({ candidate }: { candidate: typeof schema }) => assembleAbiCatalog({
    schemas: new Map([
      ['cpu-wasm32/browser', schema],
      ['webgpu-wasm64-jspi/browser', candidate],
    ]),
  });

  const missingFunction = structuredClone(schema);
  missingFunction.functions = missingFunction.functions.filter(fn => fn.name !== 'ggml_fixture_record_default');
  missingFunction.schemaSha256 = abiSchemaFingerprint({ schema: missingFunction });
  assert.throws(() => assemble({ candidate: missingFunction }), /webgpu-wasm64-jspi\/browser compared with cpu-wasm32\/browser \(missing functions ggml_fixture_record_default\)/u);

  const legacy = structuredClone(schema);
  delete legacy.semantic;
  assert.equal(renderSchemaModule({ schema }), renderSchemaModule({ schema: legacy }));
  assert.equal(abiSchemaFingerprint({ schema }), abiSchemaFingerprint({ schema: legacy }));
  assert.throws(() => assemble({ candidate: legacy }), /compiler type metadata differs/u);

  const wideConstant = structuredClone(schema);
  wideConstant.constantValues.GGML_FIXTURE_WIDTH = '9007199254740992';
  wideConstant.schemaSha256 = abiSchemaFingerprint({ schema: wideConstant });
  assert.throws(() => assemble({ candidate: wideConstant }), /safe constants differs/u);

  const wrongBridge = structuredClone(schema);
  const bridge = wrongBridge.semantic?.functions.ggml_fixture_record_default?.bridge;
  assert.ok(bridge?.kind === 'function');
  bridge.parameters[0] = { kind: 'pointer', target: { kind: 'record', name: 'unrelated_record' } };
  assert.equal(abiSchemaFingerprint({ schema }), abiSchemaFingerprint({ schema: wrongBridge }));
  assert.throws(() => renderFunctionTypes({ schema: wrongBridge }), /bridge points to incompatible storage/u);
  assert.throws(() => assemble({ candidate: wrongBridge }), /compiler type metadata differs/u);
});
