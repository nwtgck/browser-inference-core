import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { inspectSemanticTypes, type SemanticProbe } from '#tools/abi/semantic-clang';
import { temporaryDirectory } from '#tools/shared/temporary-directory';

const header = `\
#ifndef EXPECT_COMPILE_DEFINE
#error semantic type probes must retain the original defines
#endif
namespace first { struct Handle; }
namespace second { struct Handle; }
struct _Device;
enum Flag { ENABLE };
using Byte = unsigned char;
using Bytes = Byte[16];
using Device = _Device *;
using Size = __SIZE_TYPE__;
using Callback = void (*)(const char *, Flag, ...);
using Nested = const void **;
using Restricted = int * __restrict *;
using Pointed = const Bytes *;
using Equivalent = const Byte (*)[16];
using Explicit = const char *;
using TextOrNull = const char * _Nullable;
struct Params {
    Device * devices;
    struct { Flag flag; } inner;
    struct { int field; } entries[2];
};
using ParamsAlias = Params;
typedef struct { int id; } Anonymous;
extern "C" Device bind(first::Handle * primary, second::Handle * secondary, Pointed input, Callback report, const int items[]);
extern "C" void alias(Anonymous * result);
extern "C" struct Params elaborated_result();
extern "C" void bridge_result(Params * output);
`;

test('compiler-derived type identity retains scope, pointer layers, enums, callbacks, and array bounds', async () => {
  await using directory = await temporaryDirectory({ prefix: path.join(tmpdir(), 'bicore-clang-semantic-') });
  const source = path.join(directory.root, 'metadata.cpp');
  await writeFile(path.join(directory.root, 'api.hpp'), header);
  await writeFile(source, '#include "api.hpp"\n');
  const probes: SemanticProbe[] = [
    { kind: 'function', key: 'bind', name: 'bind' },
    { kind: 'function', key: 'alias', name: 'alias' },
    { kind: 'function', key: 'elaborated_result', name: 'elaborated_result' },
    { kind: 'function', key: 'bridge_result', name: 'bridge_result' },
    { kind: 'type', key: 'size', name: 'Size' },
    { kind: 'type', key: 'anonymousAlias', name: 'Anonymous' },
    { kind: 'type', key: 'equivalent', name: 'Equivalent' },
    { kind: 'type', key: 'nested', name: 'Nested' },
    { kind: 'type', key: 'restricted', name: 'Restricted' },
    { kind: 'type', key: 'text', name: 'Explicit' },
    { kind: 'type', key: 'textOrNull', name: 'TextOrNull' },
    { kind: 'value', key: 'constant', name: 'ENABLE' },
    { kind: 'field', key: 'deviceField', record: 'Params', field: 'devices' },
    { kind: 'field', key: 'inner', record: 'Params', field: 'inner' },
    { kind: 'field', key: 'aliasedInner', record: 'ParamsAlias', field: 'inner' },
    { kind: 'field', key: 'innerFlag', record: 'struct Params', field: 'inner.flag' },
    { kind: 'field', key: 'elements', record: 'Params', field: 'entries' },
    { kind: 'field', key: 'elementField', record: 'Params', field: 'entries[0].field' },
  ];
  for (const [architecture, size] of [['wasm32', 'unsigned long'], ['wasm64', 'unsigned long']] as const) {
    const types = await inspectSemanticTypes({
      compilation: {
        command: 'clang++-18',
        args: [`--target=${architecture}-unknown-unknown`, '-std=c++17', '-DEXPECT_COMPILE_DEFINE', '-c', 'metadata.cpp', '-o', 'metadata.o'],
        directory: directory.root,
        file: source,
      },
      probes,
    });
    assert.deepEqual(types.get('size'), { kind: 'builtin', name: size }, architecture);
    const bind = types.get('bind');
    assert.equal(bind?.kind, 'function');
    if (bind?.kind !== 'function') {
      throw new Error('Expected bind function');
    }
    assert.equal(bind.convention, 'cdecl');
    assert.deepEqual(bind.result, { kind: 'pointer', target: { kind: 'record', name: '_Device' } });
    assert.deepEqual(bind.parameters[0], { kind: 'pointer', target: { kind: 'record', name: 'first::Handle' } });
    assert.deepEqual(bind.parameters[1], { kind: 'pointer', target: { kind: 'record', name: 'second::Handle' } });
    assert.deepEqual(bind.parameters[2], types.get('equivalent'));
    assert.deepEqual(bind.parameters[2], {
      kind: 'pointer',
      target: {
        kind: 'array',
        length: 16,
        element: { kind: 'qualified', qualifiers: ['const'], target: { kind: 'builtin', name: 'unsigned char' } },
      },
    });
    assert.deepEqual(bind.parameters[3], {
      kind: 'pointer',
      target: {
        kind: 'function',
        convention: 'cdecl',
        variadic: true,
        prototype: true,
        result: { kind: 'builtin', name: 'void' },
        parameters: [types.get('text'), types.get('constant')],
      },
    });
    assert.deepEqual(bind.parameters[4], {
      kind: 'pointer',
      target: { kind: 'qualified', qualifiers: ['const'], target: { kind: 'builtin', name: 'int' } },
    });
    assert.deepEqual(types.get('inner'), { kind: 'record', name: 'Params.inner' });
    assert.deepEqual(types.get('aliasedInner'), types.get('inner'));
    assert.deepEqual(types.get('innerFlag'), { kind: 'enum', name: 'Flag' });
    assert.deepEqual(types.get('elements'), { kind: 'array', length: 2, element: { kind: 'record', name: 'Params.entries' } });
    assert.deepEqual(types.get('elementField'), { kind: 'builtin', name: 'int' });
    assert.deepEqual(types.get('anonymousAlias'), { kind: 'record', name: 'Anonymous' });
    assert.deepEqual(types.get('deviceField'), { kind: 'pointer', target: bind.result });
    assert.deepEqual(types.get('nested'), {
      kind: 'pointer',
      target: {
        kind: 'pointer',
        target: { kind: 'qualified', qualifiers: ['const'], target: { kind: 'builtin', name: 'void' } },
      },
    });
    assert.deepEqual(types.get('restricted'), {
      kind: 'pointer',
      target: {
        kind: 'qualified',
        qualifiers: ['restrict'],
        target: { kind: 'pointer', target: { kind: 'builtin', name: 'int' } },
      },
    });
    assert.deepEqual(types.get('text'), types.get('textOrNull'));
    const result = types.get('elaborated_result');
    const bridge = types.get('bridge_result');
    assert.ok(result?.kind === 'function' && bridge?.kind === 'function');
    assert.deepEqual(bridge.parameters, [{ kind: 'pointer', target: result.result }]);
  }
});

test('old C function declarations differ from empty prototypes, and unsupported ABI qualifiers fail closed', async () => {
  await using directory = await temporaryDirectory({ prefix: path.join(tmpdir(), 'bicore-clang-semantic-c-') });
  const source = path.join(directory.root, 'metadata.c');
  await writeFile(source, `\
int old_style();
int prototyped(void);
typedef int __attribute__((address_space(1))) Qualified;
Qualified * other_address_space(void);
typedef struct { int a; } Collision;
struct Collision { int b; };
typedef struct Collision TagAlias;
`);
  const compilation = { command: 'clang-18', args: ['-std=c17', source], directory: directory.root, file: source };
  const types = await inspectSemanticTypes({
    compilation,
    probes: [
      { kind: 'function', key: 'old_style', name: 'old_style' },
      { kind: 'function', key: 'prototyped', name: 'prototyped' },
      { kind: 'type', key: 'anonymous_typedef', name: 'Collision' },
      { kind: 'type', key: 'named_tag', name: 'struct Collision' },
      { kind: 'type', key: 'tag_alias', name: 'TagAlias' },
    ],
  });
  assert.deepEqual(types.get('old_style'), { kind: 'function', convention: 'cdecl', variadic: false, prototype: false, result: { kind: 'builtin', name: 'int' }, parameters: [] });
  assert.deepEqual(types.get('prototyped'), { kind: 'function', convention: 'cdecl', variadic: false, prototype: true, result: { kind: 'builtin', name: 'int' }, parameters: [] });
  assert.notDeepEqual(types.get('anonymous_typedef'), types.get('named_tag'));
  assert.deepEqual(types.get('named_tag'), types.get('tag_alias'));
  await assert.rejects(inspectSemanticTypes({
    compilation,
    probes: [{ kind: 'function', key: 'other_address_space', name: 'other_address_space' }],
  }), /other_address_space:.*Unsupported public compiler type qualifier/u);
});
