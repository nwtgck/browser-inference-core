import assert from 'node:assert/strict';
import test from 'node:test';
import { attachCore } from '../../../runtimes/llama-cpp/host/bindings.mjs';

function fixture({ pointerBytes, tableIndex, callbackNames }) {
  const nativePointer = { kind: 'pointer', bits: pointerBytes * 8 };
  const parameter = (kind, abiType) => ({ name: kind, cType: kind, kind, abiType });
  const schema = {
    abiVersion: 3,
    runtime: 'llama-cpp',
    pointerRepresentation: 'bigint_native',
    pointerBytes,
    schemaSha256: 'a'.repeat(64),
    functions: [],
    records: [],
    constants: [],
    constantValues: {},
    suspendingExports: [],
    callbackMetadata: { version: 2, getters: [] },
    callbacks: [
      {
        name: 'data_callback',
        returnKind: 'pointer',
        abiType: nativePointer,
        parameters: [
          parameter('pointer', nativePointer),
          parameter('u64', { kind: 'integer', bits: 64, signed: false }),
          parameter('i64', { kind: 'integer', bits: pointerBytes * 8, signed: true }),
          parameter('signed', { kind: 'integer', bits: 16, signed: true }),
          parameter('boolean', { kind: 'integer', bits: 8, signed: false }),
          parameter('float', { kind: 'float', bits: 32 }),
          parameter('float', { kind: 'float', bits: 64 }),
        ],
      },
      {
        name: 'void_callback',
        returnKind: 'void',
        abiType: { kind: 'void' },
        parameters: [],
      },
      {
        name: 'record_callback',
        returnKind: 'void',
        abiType: { kind: 'void' },
        parameters: [parameter('record', { kind: 'record', record: 'item' })],
      },
      {
        name: 'wrong_width_callback',
        returnKind: 'void',
        abiType: { kind: 'void' },
        parameters: [parameter('pointer', { kind: 'pointer', bits: pointerBytes === 4 ? 64 : 32 })],
      },
    ],
  };
  const registered = [];
  const removed = [];
  const module = {
    HEAPU8: new Uint8Array(128),
    _bicore_schema_hash: () => pointerBytes === 4 ? 32 : 32n,
    _bicore_abi_version: () => 3,
    _bicore_pointer_bytes: () => pointerBytes,
    addFunction(callback, signature) {
      registered.push({ callback, signature });
      return tableIndex;
    },
    removeFunction(pointer) {
      removed.push(pointer);
    },
  };
  module.HEAPU8.set(new TextEncoder().encode(schema.schemaSha256), 32);
  const core = attachCore(module, schema, { callbackNames });
  return { core, module, registered, removed };
}

test('Wasm32 callback pointers and integers decode by width and signedness', () => {
  const { core, registered, removed } = fixture({
    pointerBytes: 4,
    tableIndex: 17,
    callbackNames: ['data_callback'],
  });
  const pointer = core.addCallback('data_callback', (...args) => {
    assert.deepEqual(args, [0xffffffffn, 0xffffffffffffffffn, -3n, -2, 1, 1.5, 2.5]);
    return 0x80000000n;
  });
  assert.equal(pointer, 17n);
  assert.equal(registered[0].signature, 'ppjiiifd');
  assert.equal(registered[0].callback(-1, -1n, -3, 0xfffe, 1, 1.5, 2.5), 0x80000000);
  assert.throws(() => core.removeCallback(17), /Unknown registered native callback/u);
  core.removeCallback(pointer);
  assert.deepEqual(removed, [17]);
  assert.throws(() => core.removeCallback(pointer), /Unknown registered native callback/u);
});

test('Wasm64 preserves the original table index representation on removal', () => {
  for (const tableIndex of [Number.MAX_SAFE_INTEGER, 1n << 63n]) {
    const { core, registered, removed } = fixture({
      pointerBytes: 8,
      tableIndex,
      callbackNames: ['data_callback'],
    });
    const pointer = core.addCallback('data_callback', (...args) => {
      assert.deepEqual(args, [0xffffffffffffffffn, 3n, -4n, -2, 0, 1.5, 2.5]);
      return 1n << 63n;
    });
    assert.equal(pointer, BigInt(tableIndex));
    assert.equal(registered[0].signature, 'ppjjiifd');
    assert.equal(registered[0].callback(-1n, 3n, -4n, 0xfffe, 0, 1.5, 2.5), 1n << 63n);
    const other = fixture({ pointerBytes: 8, tableIndex: 5n, callbackNames: ['data_callback'] });
    assert.throws(() => other.core.removeCallback(pointer), /Unknown registered native callback/u);
    core.removeCallback(pointer);
    assert.deepEqual(removed, [tableIndex]);
  }
});

test('registration rejects unsupported names and shapes before allocating a table slot', () => {
  const { core, registered } = fixture({
    pointerBytes: 4,
    tableIndex: 17,
    callbackNames: ['record_callback', 'wrong_width_callback', 'absent_callback'],
  });
  assert.throws(() => core.addCallback('data_callback', () => 0n), /Unsupported native callback registration/u);
  assert.throws(() => core.addCallback('absent_callback', () => undefined), /No native callback declaration/u);
  assert.throws(() => core.addCallback('record_callback', () => undefined), /Unsupported native callback scalar type/u);
  assert.throws(() => core.addCallback('wrong_width_callback', () => undefined), /Unsupported native callback scalar type/u);
  assert.deepEqual(registered, []);

  const withoutRemoval = fixture({ pointerBytes: 4, tableIndex: 17, callbackNames: ['void_callback'] });
  delete withoutRemoval.module.removeFunction;
  assert.throws(() => withoutRemoval.core.addCallback('void_callback', () => undefined), /Missing native export: removeFunction/u);
  assert.deepEqual(withoutRemoval.registered, []);

  const untyped = fixture({ pointerBytes: 4, tableIndex: 17 });
  assert.throws(() => untyped.core.addCallback('void_callback', () => undefined), /Unsupported native callback registration/u);
  assert.deepEqual(untyped.registered, []);
});

test('callbacks reject async and invalid return values', () => {
  const { core, registered } = fixture({
    pointerBytes: 4,
    tableIndex: 17,
    callbackNames: ['data_callback', 'void_callback'],
  });
  const addVoid = callback => core.addCallback('void_callback', callback);
  let pointer = addVoid(() => undefined);
  assert.equal(registered[0].signature, 'v');
  assert.equal(registered[0].callback(), undefined);
  core.removeCallback(pointer);

  pointer = addVoid(() => 1);
  assert.throws(() => registered[1].callback(), /Expected a void native result/u);
  core.removeCallback(pointer);

  pointer = addVoid(async () => undefined);
  assert.throws(() => registered[2].callback(), /must return synchronously/u);
  core.removeCallback(pointer);

  pointer = core.addCallback('data_callback', () => 1n << 32n);
  assert.throws(() => registered[3].callback(0, 0n, 0, 0, 0, 0, 0), /Invalid native pointer/u);
  core.removeCallback(pointer);
});
