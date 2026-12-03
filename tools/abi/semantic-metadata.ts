import type { AbiRecord, AbiSchema, CSemanticType, SemanticAbi } from '#dto/shared';
import type { Compilation } from './clang.js';
import type { Declarations } from './declarations.js';
import { inspectSemanticTypes, type SemanticProbe } from './semantic-clang.js';

/** Clang gives nested by-value records names relative to their owner's field.
 * For an array field, select its element before probing a nested record. */
function recordFieldPath({ rootName, path, records }: {
  rootName: string; path: readonly string[]; records: ReadonlyMap<string, AbiRecord>;
}): string[] {
  const selectors: string[] = [];
  let recordName = rootName;
  for (const name of path) {
    const field = records.get(recordName)?.fields.find(field => field.name === name);
    if (!field) {
      throw new Error(`Missing compiler field declaration for ${recordName}.${name}`);
    }
    selectors.push(name + '[0]'.repeat(field.abiType.dimensions?.length ?? 0));
    recordName += '.' + name;
  }
  return selectors;
}

export async function inspectSemanticAbi({ schema, declarations, compilation, bridgeCompilation }: {
  schema: AbiSchema; declarations: Declarations; compilation: Compilation; bridgeCompilation: Compilation;
}): Promise<SemanticAbi> {
  const probes: SemanticProbe[] = [];
  const bridgeProbes: SemanticProbe[] = [];
  const occupiedNames = new Set<string>();
  for (const fn of schema.functions) {
    probes.push({ kind: 'function', key: `function:${fn.name}`, name: fn.name });
    if (fn.bridge) {
      bridgeProbes.push({ kind: 'function', key: fn.name, name: fn.export.slice(1) });
    }
    for (const type of [fn.returnType, ...fn.parameters.map(parameter => parameter.cType)]) {
      for (const name of type.match(/[A-Za-z_]\w*/gu) ?? []) {
        occupiedNames.add(name);
      }
    }
  }

  const records = new Map(schema.records.map(record => [record.name, record]));
  for (const record of schema.records) {
    const [rootName, ...path] = record.name.split('.');
    const root = rootName && declarations.recordDeclarations.get(rootName);
    if (!root) {
      throw new Error(`Missing compiler declaration for ${record.name}`);
    }
    const recordKey = `record:${record.name}`;
    const selectors = recordFieldPath({ rootName, path, records });
    probes.push(path.length
      ? { kind: 'field', key: recordKey, record: root.cType, field: selectors.join('.') }
      : { kind: 'type', key: recordKey, name: root.cType });
    for (const field of record.fields) {
      probes.push({ kind: 'field', key: `field:${record.name}.${field.name}`, record: root.cType, field: [...selectors, field.name].join('.') });
      for (const name of field.cType.match(/[A-Za-z_]\w*/gu) ?? []) {
        occupiedNames.add(name);
      }
    }
  }

  const aliases = new Set(schema.callbacks.map(callback => callback.name));
  for (const name of declarations.aliases.keys()) {
    if (occupiedNames.has(name) && /^(?:(?:ggml|gguf|llama|mtmd|sd|speech)_|(?:u?int\d+|u?intptr|s?size|ptrdiff|off)_t$)/u.test(name)) {
      aliases.add(name);
    }
  }
  for (const name of aliases) {
    probes.push({ kind: 'type', key: `alias:${name}`, name });
  }

  const enumConstants: SemanticAbi['enumConstants'] = Object.create(null);
  for (const [name, members] of declarations.enums) {
    if (name.startsWith('Bicore')) {
      continue;
    }
    for (const member of members.keys()) {
      if (Object.hasOwn(schema.constantValues, member)) {
        enumConstants[member] = { kind: 'enum', name };
      }
    }
  }

  const types = await inspectSemanticTypes({ compilation, probes });
  const bridgeTypes = bridgeProbes.length ? await inspectSemanticTypes({ compilation: bridgeCompilation, probes: bridgeProbes }) : new Map<string, CSemanticType>();
  function typeFor({ key }: { key: string }): CSemanticType {
    const type = types.get(key);
    if (!type) {
      throw new Error(`Compiler produced no semantic type for ${key}`);
    }
    return type;
  }
  return {
    version: 1,
    functions: Object.fromEntries(schema.functions.map(fn => [fn.name, {
      declaration: typeFor({ key: `function:${fn.name}` }),
      ...(fn.bridge ? { bridge: bridgeTypes.get(fn.name) } : {}),
    }])),
    records: Object.fromEntries(schema.records.map(record => [record.name, {
      type: typeFor({ key: `record:${record.name}` }),
      fields: Object.fromEntries(record.fields.map(field => [field.name, typeFor({ key: `field:${record.name}.${field.name}` })])),
    }])),
    aliases: Object.fromEntries([...aliases].map(name => [name, typeFor({ key: `alias:${name}` })])),
    enumConstants,
  };
}
