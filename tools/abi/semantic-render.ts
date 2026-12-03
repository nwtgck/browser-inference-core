import { createHash } from 'node:crypto';
import type { AbiSchema, CSemanticType, Kind, SemanticAbi } from '#dto/shared';
import { renderSemanticHost } from './semantic-host.js';
import { cTypePrelude } from './semantic-types.js';

const builtinNames = new Map<string, string>([
  ['void', 'CVoid'], ['bool', 'CBool'], ['_Bool', 'CBool'], ['char', 'CChar'],
  ['signed char', 'CSChar'], ['unsigned char', 'CUChar'], ['short', 'CShort'], ['unsigned short', 'CUShort'],
  ['int', 'CInt'], ['unsigned int', 'CUInt'], ['long', 'CLong'], ['unsigned long', 'CULong'],
  ['long long', 'CLongLong'], ['unsigned long long', 'CULongLong'],
]);

function typeName({ name }: { name: string }): string {
  const fixedInteger = /^(u?)int(8|16|32|64)_t$/u.exec(name);
  if (fixedInteger) {
    return `C${fixedInteger[1] ? 'U' : ''}Int${fixedInteger[2]}`;
  }
  return 'C' + (name.match(/[A-Za-z0-9]+/gu) ?? []).map(word => word.charAt(0).toUpperCase() + word.slice(1)).join('');
}

function unqualified({ type }: { type: CSemanticType }): CSemanticType {
  switch (type.kind) {
  case 'qualified': return type.target;
  default: return type;
  }
}

function constantQualified({ type }: { type: CSemanticType }): CSemanticType {
  switch (type.kind) {
  case 'qualified': return { ...type, qualifiers: [...new Set(['const' as const, ...type.qualifiers])].sort() };
  case 'array': return { ...type, element: constantQualified({ type: type.element }) };
  default: return { kind: 'qualified', qualifiers: ['const'], target: type };
  }
}

function readonlyStorage({ type }: { type: CSemanticType }): boolean {
  switch (type.kind) {
  case 'qualified': return type.qualifiers.includes('const');
  case 'array': return readonlyStorage({ type: type.element });
  default: return false;
  }
}

function prototype({ type, name }: { type: CSemanticType; name: string }): Extract<CSemanticType, { kind: 'function' }> {
  if (type.kind !== 'function' || !type.prototype || type.variadic) {
    throw new Error(`Unsupported public C function type: ${name}`);
  }
  return type;
}

export type SemanticFunction = { name: string; parameterTypes: string[]; resultType: string; transport: 'number' | 'bigint' | 'void' };

const valueModes = {
  input: { pointer: 'PointerArgument', reference: 'NonNullPointerArgument', narrowBool: true },
  result: { pointer: 'NullablePtr', reference: 'Ptr', narrowBool: true },
  field: { pointer: 'NullablePtr', reference: 'Ptr', narrowBool: false },
} as const;

const namedDescriptor = { builtin: 'CBuiltin', record: 'CRecord', enum: 'CEnum' } as const;

const callbackScalarKinds = new Set<Kind>(['pointer', 'boolean', 'signed', 'unsigned', 'float', 'u64', 'i64']);

export function safeConstantNames({ schema }: { schema: Pick<AbiSchema, 'constants' | 'constantValues'> }): string[] {
  return schema.constants.filter(name => {
    const value = schema.constantValues[name];
    return value !== undefined && Number.isSafeInteger(Number(BigInt(value)));
  });
}

export function renderSemanticInterface({ schema, semantic }: { schema: Pick<AbiSchema, 'functions' | 'records' | 'constants' | 'constantValues' | 'callbacks'>; semantic: SemanticAbi }): {
  declarations: string; functions: SemanticFunction[]; host: string; callbackNames: string[];
} {
  const names = new Map<string, string>();
  const definitions = new Map<string, string>();
  const owners = new Map<string, string>(['CNumber', 'CQualified', 'CReference', 'CPointer', 'CArray', 'CFunction', 'CRecord', 'CEnum', 'CBuiltin', 'CQualifier', 'CEnumValue', 'CDataPointee'].map(name => [name, 'generated']));

  function reserve({ identity, preferred }: { identity: string; preferred: string }): string {
    const current = names.get(identity);
    if (current) {
      return current;
    }
    const name = owners.has(preferred) ? `${preferred}_${createHash('sha256').update(identity).digest('hex').slice(0, 8)}` : preferred;
    if (owners.has(name)) {
      throw new Error(`Conflicting C type alias ${name}`);
    }
    names.set(identity, name);
    owners.set(name, identity);
    return name;
  }

  function descriptor({ type }: { type: CSemanticType }): string {
    switch (type.kind) {
    case 'builtin': case 'record': case 'enum': {
      const builtin = type.kind === 'builtin';
      const key = `${type.kind}:${type.name === '_Bool' ? 'bool' : type.name}`;
      const name = reserve({ identity: key, preferred: (builtin ? builtinNames.get(type.name) : undefined) ?? typeName({ name: type.name }) });
      const wrapper = namedDescriptor[type.kind];
      definitions.set(name, `${wrapper}<${JSON.stringify(type.name === '_Bool' ? 'bool' : type.name)}>`);
      return name;
    }
    case 'pointer': return `CPointer<${descriptor({ type: type.target })}>`;
    case 'lvalue_reference': return `CReference<${descriptor({ type: type.target })}, 'lvalue'>`;
    case 'rvalue_reference': return `CReference<${descriptor({ type: type.target })}, 'rvalue'>`;
    case 'qualified': return `CQualified<${descriptor({ type: type.target })}, ${type.qualifiers.map(value => JSON.stringify(value)).join(' | ')}>`;
    case 'array': return `CArray<${descriptor({ type: type.element })}, ${type.length ?? 'undefined'}>`;
    case 'function': return `CFunction<[${type.parameters.map(parameter => descriptor({ type: parameter })).join(', ')}], ${descriptor({ type: type.result })}, ${JSON.stringify(type.convention)}, ${type.variadic}, ${type.prototype}, ${type.exceptionSpec === undefined ? 'undefined' : JSON.stringify(type.exceptionSpec)}>`;
    default: {
      const exhaustive: never = type;
      throw new Error(`Unsupported C type descriptor: ${JSON.stringify(exhaustive)}`);
    }
    }
  }

  // Reserve the common types before compiler encounter order can affect names.
  for (const name of builtinNames.keys()) {
    descriptor({ type: { kind: 'builtin', name } });
  }

  function valueType({ type, kind, direction }: { type: CSemanticType; kind: Kind; direction: keyof typeof valueModes }): string {
    const plain = unqualified({ type });
    const mode = valueModes[direction];
    switch (kind) {
    case 'pointer': {
      switch (plain.kind) {
      case 'pointer': {
        const target = descriptor({ type: plain.target });
        switch (plain.target.kind) {
        case 'function': return `NullableFnPtr<${target}>`;
        default: return `${mode.pointer}<${target}>`;
        }
      }
      case 'lvalue_reference': case 'rvalue_reference':
        return `${mode.reference}<${descriptor({ type: plain.target })}>`;
      default: throw new Error(`Pointer transport has no C pointer type: ${JSON.stringify(type)}`);
      }
    }
    case 'void':
      if (plain.kind !== 'builtin' || plain.name !== 'void') {
        throw new Error(`Void transport has C value type ${JSON.stringify(type)}`);
      }
      return 'void';
    case 'boolean': case 'signed': case 'unsigned': case 'float': case 'u64': case 'i64': {
      const wide = kind === 'u64' || kind === 'i64';
      switch (plain.kind) {
      case 'enum': return `CEnumValue<${descriptor({ type: plain })}${wide ? ', bigint' : ''}>`;
      case 'builtin': return kind === 'boolean' && mode.narrowBool ? 'CNumber<0 | 1>' : `CNumber<${wide ? 'bigint' : 'number'}>`;
      default: throw new Error(`Numeric transport has incompatible C type: ${JSON.stringify(type)}`);
      }
    }
    case 'record': case 'array':
      throw new Error(`Unlowered C value: ${JSON.stringify(type)}`);
    default: {
      const exhaustive: never = kind;
      throw new Error(String(exhaustive));
    }
    }
  }

  const functions: SemanticFunction[] = [];
  for (const fn of schema.functions) {
    const facts = semantic.functions[fn.name];
    if (!facts || fn.bridge !== (facts.bridge !== undefined)) {
      throw new Error(`Missing semantic C or bridge signature for ${fn.name}`);
    }
    const declaration = prototype({ type: facts.declaration, name: fn.name });
    const bridge = prototype({ type: facts.bridge ?? facts.declaration, name: fn.export });
    const output = fn.returnKind === 'record';
    if (declaration.parameters.length !== fn.parameters.length || bridge.parameters.length !== fn.parameters.length + Number(output)) {
      throw new Error(`C declaration arity differs from ABI: ${fn.name}`);
    }

    function parameterType({ original, lowered, kind, outputStorage, name }: {
      original: CSemanticType | undefined; lowered: CSemanticType | undefined; kind: Kind; outputStorage: boolean; name: string;
    }): string {
      if (!original || !lowered) {
        throw new Error(`Missing C parameter type: ${name}`);
      }
      switch (kind) {
      case 'record':
        if (lowered.kind !== 'pointer' || descriptor({ type: unqualified({ type: lowered.target }) }) !== descriptor({ type: unqualified({ type: original }) }) || (outputStorage && readonlyStorage({ type: lowered.target }))) {
          throw new Error(`C aggregate bridge points to incompatible storage: ${name}`);
        }
        return `NonNullPointerArgument<${descriptor({ type: lowered.target })}>`;
      default:
        if (facts?.bridge && descriptor({ type: original }) !== descriptor({ type: lowered })) {
          throw new Error(`C bridge changed the parameter type: ${name}`);
        }
        return valueType({ type: lowered, kind, direction: 'input' });
      }
    }

    const parameters = fn.parameters.map((parameter, index) => parameterType({ original: declaration.parameters[index], lowered: bridge.parameters[index + Number(output)], kind: parameter.kind, outputStorage: false, name: `${fn.name}.${parameter.name}` }));
    if (output) {
      parameters.unshift(parameterType({ original: declaration.result, lowered: bridge.parameters[0], kind: 'record', outputStorage: true, name: `${fn.name} result` }));
    } else if (facts.bridge && descriptor({ type: declaration.result }) !== descriptor({ type: bridge.result })) {
      throw new Error(`C bridge changed the result type: ${fn.name}`);
    }
    const resultKind = output ? 'void' : fn.returnKind;
    const transport = functionTransport({ kind: resultKind });
    functions.push({ name: fn.name, parameterTypes: parameters, resultType: valueType({ type: bridge.result, kind: resultKind, direction: 'result' }), transport });
  }

  const records = schema.records.map(record => {
    const facts = semantic.records[record.name];
    if (!facts || facts.type.kind !== 'record') {
      throw new Error(`Missing record type ${record.name}`);
    }
    return {
      name: record.name,
      pointer: `Ptr<${descriptor({ type: facts.type })}>`,
      readonlyPointer: `Ptr<${descriptor({ type: constantQualified({ type: facts.type }) })}>`,
      fields: record.fields.map(field => {
        const type = facts.fields[field.name];
        if (!type) {
          throw new Error(`Missing C field type ${record.name}.${field.name}`);
        }
        const scalar = field.kind !== 'record' && field.kind !== 'array';
        return {
          name: field.name,
          read: scalar ? valueType({ type, kind: field.kind, direction: 'field' }) : undefined,
          write: scalar && !readonlyStorage({ type }) ? valueType({ type, kind: field.kind, direction: 'input' }) : undefined,
          address: `Ptr<${descriptor({ type })}>`,
          readonlyAddress: `Ptr<${descriptor({ type: constantQualified({ type }) })}>`,
        };
      }),
    };
  });

  for (const [alias, type] of Object.entries(semantic.aliases)) {
    const target = descriptor({ type });
    const preferred = typeName({ name: alias });
    if (preferred !== target) {
      definitions.set(reserve({ identity: `alias:${alias}`, preferred }), target);
    }
  }

  const callbacks: string[] = ['export interface NativeCallbackRegistry {'];
  const callbackNames: string[] = [];
  for (const callback of schema.callbacks) {
    const type = semantic.aliases[callback.name];
    if (type?.kind !== 'pointer' || type.target.kind !== 'function') {
      continue;
    }
    const fn = type.target;
    if (fn.convention !== 'cdecl' || !fn.prototype || fn.variadic || fn.exceptionSpec !== undefined ||
      !['void', ...callbackScalarKinds].includes(callback.returnKind) ||
      !callback.parameters.every(parameter => callbackScalarKinds.has(parameter.kind))) {
      continue;
    }
    if (fn.parameters.length !== callback.parameters.length) {
      throw new Error(`Callback C declaration arity differs from ABI: ${callback.name}`);
    }
    const args = callback.parameters.map((parameter, index) => {
      const type = fn.parameters[index];
      if (!type) {
        throw new Error(`Missing callback C parameter type: ${callback.name}[${index}]`);
      }
      return `arg${index}: ${valueType({ type, kind: parameter.kind, direction: 'result' })}`;
    });
    let result: string;
    switch (callback.returnKind) {
    case 'void': result = 'undefined';
      break;
    default: result = valueType({ type: fn.result, kind: callback.returnKind, direction: 'input' });
    }
    callbacks.push(`  addCallback(name: ${JSON.stringify(callback.name)}, handler: (${args.join(', ')}) => ${result}): RegisteredFnPtr<${descriptor({ type: fn })}>;`);
    callbackNames.push(callback.name);
  }
  if (!callbackNames.length) {
    callbacks.push('  addCallback(name: never, handler: never): never;');
  }
  callbacks.push('  removeCallback(pointer: RegisteredCallback): void;', '}', '',
    `export type NativeCallbackName = ${callbackNames.map(name => JSON.stringify(name)).join(' | ') || 'never'};`,
    'export const callbackNames: readonly NativeCallbackName[];', '');

  const constants: Record<string, string> = {};
  for (const name of safeConstantNames({ schema })) {
    const type = semantic.enumConstants[name];
    switch (type?.kind) {
    case 'enum': constants[name] = `CEnumValue<${descriptor({ type })}>`;
      break;
    default: constants[name] = 'CNumber';
    }
  }
  const aliases = [...definitions].sort(([left], [right]) => left < right ? -1 : left === right ? 0 : 1).map(([name, definition]) => `export type ${name} = ${definition};`);
  return { declarations: cTypePrelude + '\n' + aliases.join('\n') + '\n', functions, host: renderSemanticHost({ records, constants }) + callbacks.join('\n'), callbackNames };
}

function functionTransport({ kind }: { kind: Kind }): SemanticFunction['transport'] {
  switch (kind) {
  case 'void': return 'void';
  case 'pointer': case 'i64': case 'u64': return 'bigint';
  case 'boolean': case 'signed': case 'unsigned': case 'float': return 'number';
  case 'record': case 'array': throw new Error(`Unlowered C function result: ${kind}`);
  default: {
    const exhaustive: never = kind;
    throw new Error(String(exhaustive));
  }
  }
}
