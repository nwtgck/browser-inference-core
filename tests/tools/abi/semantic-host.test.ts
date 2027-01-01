import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import ts from 'typescript';
import { renderSemanticHost } from '#tools/abi/semantic-host';
import { cTypePrelude } from '#tools/abi/semantic-types';
import { temporaryDirectory } from '#tools/shared/temporary-directory';

test('compiled generated memory types preserve field, record, qualifier and value relationships', async () => {
  await using directory = await temporaryDirectory({ prefix: join(tmpdir(), 'bicore-semantic-host-') });
  const native = join(directory.root, 'native.d.mts');
  const foreign = join(directory.root, 'foreign.d.mts');
  const consumer = join(directory.root, 'consumer.mts');
  const declarations = cTypePrelude + `\
export type CVoid = CBuiltin<'void'>;
export type CChar = CBuiltin<'char'>;
export type CFlags = CEnum<'flags'>;
export type CMode = CEnum<'mode'>;
export type CState = CRecord<'state'>;
export type CContext = CRecord<'context'>;
` + renderSemanticHost({
    records: [
      {
        name: 'state',
        pointer: 'Ptr<CState>',
        readonlyPointer: "Ptr<CQualified<CState, 'const'>>",
        fields: [
          { name: 'mode', read: 'CEnumValue<CMode>', write: 'CEnumValue<CMode>', address: 'Ptr<CMode>', readonlyAddress: "Ptr<CQualified<CMode, 'const'>>" },
          { name: 'active', read: 'CNumber', write: '0 | 1', address: "Ptr<CBuiltin<'bool'>>", readonlyAddress: "Ptr<CQualified<CBuiltin<'bool'>, 'const'>>" },
          { name: 'path', read: 'NullablePtr<CChar>', write: undefined, address: "Ptr<CQualified<CPointer<CChar>, 'const'>>", readonlyAddress: "Ptr<CQualified<CPointer<CChar>, 'const'>>" },
          { name: 'context', read: undefined, write: undefined, address: 'Ptr<CContext>', readonlyAddress: "Ptr<CQualified<CContext, 'const'>>" },
        ],
      },
      {
        name: 'context',
        pointer: 'Ptr<CContext>',
        readonlyPointer: "Ptr<CQualified<CContext, 'const'>>",
        fields: [{ name: 'mode', read: 'CNumber', write: 'CNumber', address: "Ptr<CBuiltin<'int'>>", readonlyAddress: "Ptr<CQualified<CBuiltin<'int'>, 'const'>>" }],
      },
    ],
    constants: { MODE_ON: 'CEnumValue<CMode>', FLAG_FAST: 'CEnumValue<CFlags>', MAX_LENGTH: 'CNumber' },
  });
  await Promise.all([
    writeFile(native, declarations),
    writeFile(foreign, declarations),
    writeFile(consumer, `\
import type { CChar, CContext, CFunction, CMode, CPointer, CState, CQualified, CVoid, CEnumValue, NativeMemory, NullablePtr, Ptr } from './native.mjs';
import type { NativeMemory as ForeignMemory } from './foreign.mjs';
declare const memory: NativeMemory;
declare const foreign: ForeignMemory;
declare const readonlyState: Ptr<CQualified<CState, 'const'>>;
declare const stateOrReadonly: Ptr<CState> | typeof readonlyState;
declare const record: 'context' | 'state';
type CCallback = CFunction<[], CVoid, 'cdecl', false, true, undefined>;
declare const callbackSlot: Ptr<CPointer<CCallback>>;
declare const readonlySlot: Ptr<CQualified<CPointer<CState>, 'const'>>;
const state = memory.allocRecord('state');
const path: NullablePtr<CChar> = memory.getField('state', readonlyState, 'path');
const pathViaSlot: NullablePtr<CChar> = memory.readPointer(memory.fieldAddress('state', state, 'path'));
const active: number = memory.getField('state', state, 'active');
const mode: CEnumValue<CMode> = memory.getField('state', state, 'mode');
const context: Ptr<CContext> = memory.fieldAddress('state', state, 'context');
const readonlyContext: Ptr<CQualified<CContext, 'const'>> = memory.fieldAddress('state', stateOrReadonly, 'context');
const count: number = memory.getField('context', readonlyContext, 'mode');
const query: ['state', Ptr<CState>, 'mode'] | ['context', Ptr<CContext>, 'mode'] = record === 'state' ? ['state', state, 'mode'] : ['context', context, 'mode'];
const matched: number = memory.getField(...query);
const slot = memory.allocPointer<CState>();
const stored: NullablePtr<CState> = memory.readPointer(readonlySlot);
memory.writePointer(slot, stored);
memory.writePointer(slot, 0n);
memory.writePointer(slot, state);
const pointerToCallbackSlot = memory.allocPointer<CPointer<CCallback>>();
memory.writePointer(pointerToCallbackSlot, callbackSlot);
memory.free(slot);
memory.free(pointerToCallbackSlot);
memory.free(state);
memory.free(memory.utf8('text'));
memory.free(0n);
memory.readUtf8(path);
memory.bytes(context, memory.recordSize('context'));
const owned: Uint8Array<ArrayBuffer> = memory.copyBytes(readonlyContext, 1n);
// @ts-expect-error A data pointer must belong to the calling runtime.
memory.copyBytes(foreign.allocRecord('state'), 1);
// @ts-expect-error A nullable pointer must be checked before copying.
memory.copyBytes(path, 1);
memory.setField('state', state, 'mode', memory.constant('MODE_ON'));
memory.setField('state', state, 'active', 1);
// @ts-expect-error A shared field name does not make unrelated records interchangeable.
memory.getField(record, state, 'mode');
// @ts-expect-error Field names belong to their record.
memory.getField('context', memory.allocRecord('context'), 'active');
// @ts-expect-error A compound field uses a field address.
memory.getField('state', state, 'context');
// @ts-expect-error A compound field cannot be overwritten with a scalar.
memory.setField('state', state, 'context', 0n);
// @ts-expect-error The pointer slot is itself const.
memory.setField('state', state, 'path', 0n);
// @ts-expect-error Read-only record storage cannot be written.
memory.setField('context', readonlyContext, 'mode', 1);
// @ts-expect-error Read-only record storage cannot produce a mutable view.
memory.bytes(readonlyContext, 1);
// @ts-expect-error Native boolean write arguments are 0 or 1.
memory.setField('state', state, 'active', 2);
// @ts-expect-error Enum values with equal numeric values are still distinct types.
memory.setField('state', state, 'mode', memory.constant('FLAG_FAST'));
// @ts-expect-error Constant names are generated from the runtime metadata.
memory.constant('UNDECLARED');
// @ts-expect-error Low-level integers cannot be interpreted as record storage.
memory.fieldAddress('state', 10n, 'mode');
// @ts-expect-error NULL cannot be dereferenced.
memory.getField('state', 0n, 'mode');
// @ts-expect-error Each runtime owns its pointer type even for the same record name.
memory.getField('state', foreign.allocRecord('state'), 'mode');
// @ts-expect-error A foreign address is not a numeric size.
memory.alloc(foreign.allocRecord('state'));
// @ts-expect-error The slot requires pointers to the same C type.
memory.writePointer(slot, context);
// @ts-expect-error A read-only slot cannot be overwritten.
memory.writePointer(readonlySlot, state);
// @ts-expect-error Function pointer storage cannot use data-pointer width.
memory.allocPointer<CCallback>();
// @ts-expect-error A callback table entry is not a data address.
memory.readPointer(callbackSlot);
// @ts-expect-error An interior field address is not a host allocation.
memory.free(context);
// @ts-expect-error A value read from a slot could be borrowed or allocated by native code.
memory.free(stored);
// @ts-expect-error A foreign runtime owns a different set of host allocations.
memory.free(foreign.allocRecord('state'));
`),
  ]);
  const options: ts.CompilerOptions = {
    target: ts.ScriptTarget.ES2023,
    module: ts.ModuleKind.NodeNext,
    strict: true,
    exactOptionalPropertyTypes: true,
    noEmit: true,
    types: [],
  };
  const diagnostics = ts.getPreEmitDiagnostics(ts.createProgram([consumer], options));
  assert.equal(diagnostics.length, 0, ts.formatDiagnosticsWithColorAndContext(diagnostics, {
    getCanonicalFileName: file => file,
    getCurrentDirectory: () => directory.root,
    getNewLine: () => '\n',
  }));
});
