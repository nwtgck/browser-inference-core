import { createHash } from 'node:crypto';
import type { AbiCatalog, AbiSchema, Kind } from '#dto/shared';
import { renderSemanticInterface, safeConstantNames } from './semantic-render.js';

type FunctionSchema = Pick<AbiSchema, 'functions'> | AbiSchema;

/** Canonicalize owned JSON data, never C/C++ source text. */
export function canonicalJson({ value }: { value: unknown }): string {
  const encode = ({ entry }: { entry: unknown }): string => {
    if (entry === null || typeof entry !== 'object') {
      const result = JSON.stringify(entry);
      if (result === undefined) {
        throw new TypeError('Non-JSON ABI value');
      }
      return result;
    }
    if (Array.isArray(entry)) {
      return '[' + entry.map((item: unknown) => encode({ entry: item })).join(',') + ']';
    }
    return '{' + Object.entries(entry).filter(([, item]) => item !== undefined).sort(([left], [right]) => left.localeCompare(right)).map(([key, item]) => JSON.stringify(key) + ':' + encode({ entry: item })).join(',') + '}';
  };
  return encode({ entry: value });
}

function runtimeAbi({ schema }: { schema: AbiSchema | AbiCatalog }): AbiSchema | AbiCatalog {
  const { semantic: _semantic, ...abi } = schema;
  if ('targets' in schema) {
    return { ...abi, targets: Object.fromEntries(Object.entries(schema.targets).map(([name, target]) => [name, runtimeAbi({ schema: target })])) };
  }
  return abi;
}

export function abiSchemaFingerprint({ schema }: { schema: AbiSchema | AbiCatalog }): string {
  const { schemaSha256: _schemaSha256, ...data } = runtimeAbi({ schema });
  return createHash('sha256').update(canonicalJson({ value: data })).digest('hex');
}

export function publicDeclarations({ schema }: { schema: AbiSchema }) {
  return {
    runtime: schema.runtime,
    functions: schema.functions.map(({ name, returnType, returnKind, parameters }) => ({ name, returnType, returnKind, parameters: parameters.map(({ name: parameterName, cType, kind }) => ({ name: parameterName, cType, kind })) })),
    records: schema.records.map(({ name, cType, fields }) => ({ name, cType, fields: fields.map(({ name: fieldName, cType: fieldType, kind }) => ({ name: fieldName, cType: fieldType, kind })) })),
    constants: schema.constants,
    safeConstantNames: schema.semantic && safeConstantNames({ schema }),
    callbacks: schema.semantic && schema.callbacks.map(({ name, returnKind, parameters }) => ({ name, returnKind, parameters: parameters.map(parameter => parameter.kind) })),
    semantic: schema.semantic,
  };
}

type PublicDeclarations = ReturnType<typeof publicDeclarations>;

function describeDeclarationDifferences({ reference, candidate }: { reference: PublicDeclarations; candidate: PublicDeclarations }): string {
  const differences: string[] = [];
  for (const section of ['functions', 'records', 'callbacks'] as const) {
    const left = reference[section] ?? [];
    const right = candidate[section] ?? [];
    const expected = new Map(left.map(entry => [entry.name, canonicalJson({ value: entry })]));
    const actual = new Map(right.map(entry => [entry.name, canonicalJson({ value: entry })]));
    const changes = [
      ['missing', [...expected.keys()].filter(name => !actual.has(name))],
      ['extra', [...actual.keys()].filter(name => !expected.has(name))],
      ['changed', [...actual.keys()].filter(name => expected.has(name) && expected.get(name) !== actual.get(name))],
    ] as const;
    for (const [kind, names] of changes) {
      if (names.length > 0) {
        const omitted = names.length > 6 ? ` (+${names.length - 6} more)` : '';
        differences.push(`${kind} ${section} ${names.slice(0, 6).join(', ')}${omitted}`);
      }
    }
    if (changes.every(([, names]) => names.length === 0) && canonicalJson({ value: left }) !== canonicalJson({ value: right })) {
      differences.push(`${section} order differs`);
    }
  }
  for (const [section, label] of [
    ['runtime', 'runtime'],
    ['constants', 'constants'],
    ['safeConstantNames', 'safe constants'],
    ['semantic', 'compiler type metadata'],
  ] as const) {
    if (canonicalJson({ value: { data: reference[section] } }) !== canonicalJson({ value: { data: candidate[section] } })) {
      differences.push(`${label} differs`);
    }
  }
  return differences.join(', ');
}

export function assembleAbiCatalog({ schemas }: { schemas: ReadonlyMap<string, AbiSchema> }): AbiCatalog {
  const firstTarget = schemas.entries().next().value;
  if (!firstTarget) {
    throw new Error('An ABI catalog needs at least one compiled target');
  }
  const [referenceName, first] = firstTarget;
  const reference = publicDeclarations({ schema: first });
  const declarations = canonicalJson({ value: reference });
  const targets: Record<string, AbiSchema> = {};
  for (const [name, schema] of schemas) {
    if (abiSchemaFingerprint({ schema }) !== schema.schemaSha256) {
      throw new Error('ABI metadata fingerprint differs from its data');
    }
    const candidate = publicDeclarations({ schema });
    if (canonicalJson({ value: candidate }) !== declarations) {
      const differences = describeDeclarationDifferences({ reference, candidate });
      throw new Error(`Runtime targets expose different public declarations. ${name} compared with ${referenceName} (${differences}).`);
    }
    const previous = targets[schema.schemaSha256];
    if (previous && canonicalJson({ value: previous }) !== canonicalJson({ value: schema })) {
      throw new Error('Conflicting ABI fingerprint');
    }
    targets[schema.schemaSha256] = schema;
  }
  const catalog: AbiCatalog = { ...first, targets };
  catalog.schemaSha256 = abiSchemaFingerprint({ schema: catalog });
  return catalog;
}

export function renderSchemaModule({ schema }: { schema: AbiSchema | AbiCatalog }): string {
  return 'export default ' + JSON.stringify(runtimeAbi({ schema })) + ';\n';
}

export function jsType({ kind }: { kind: Kind }): string {
  switch (kind) {
  case 'pointer': case 'record': case 'u64': case 'i64': return 'bigint';
  case 'void': return 'void';
  case 'boolean': case 'signed': case 'unsigned': case 'float': return 'number';
  case 'array': throw new Error('An array cannot cross a C function boundary without decay');
  default: {
    const exhaustive: never = kind;
    throw new Error(String(exhaustive));
  }
  }
}

/** Aggregate returns use caller-provided storage in the ordinary bridge. */
export function loweredReturn({ kind }: { kind: Kind }): { kind: Kind; output: boolean } {
  switch (kind) {
  case 'record': return { kind: 'void', output: true };
  default: return { kind, output: false };
  }
}

function semanticInterface({ schema }: { schema: FunctionSchema }) {
  return 'semantic' in schema && schema.semantic ? renderSemanticInterface({ schema, semantic: schema.semantic }) : undefined;
}

export function renderFunctionTypes({ schema }: { schema: FunctionSchema }): string {
  const semantic = semanticInterface({ schema });
  const lines = semantic ? [semantic.declarations] : [];
  lines.push('/** Public C API. Pointers and pointer-sized integers are normalized to bigint. */', 'export interface LowLevelFunctions {');
  for (const [index, fn] of schema.functions.entries()) {
    const signature = semantic?.functions[index];
    const result = loweredReturn({ kind: fn.returnKind });
    const parameters: string[] = result.output ? [`out: ${signature?.parameterTypes[0] ?? 'bigint'}`] : [];
    for (const [index, parameter] of fn.parameters.entries()) {
      const name = signature ? parameterLabel({ name: parameter.name, index }) : `arg${index}`;
      parameters.push(`${name}: ${signature?.parameterTypes[index + Number(result.output)] ?? jsType({ kind: parameter.kind })}`);
    }
    lines.push(`  ${fn.name}(${parameters.join(', ')}): Promise<${signature?.resultType ?? jsType({ kind: result.kind })}>;`);
  }
  lines.push('}', 'export type NativeScalar = number | bigint;', 'export type NativeCall = {', '  name: keyof LowLevelFunctions;', '  args: readonly NativeScalar[];', '};', 'export interface NativeInvoker {', '  number(call: NativeCall): Promise<number>;', '  bigint(call: NativeCall): Promise<bigint>;', '  void(call: NativeCall): Promise<void>;', '}', 'export function createLowLevelFunctions({ invoker }: { invoker: NativeInvoker }): LowLevelFunctions;', '');
  if (semantic) {
    lines.push(semantic.host);
  }
  return lines.join('\n');
}

const reservedParameters = new Set('arguments await break case catch class const continue debugger default delete do else enum eval export extends false finally for function if implements import in instanceof interface let new null out package private protected public return static super switch this throw true try typeof var void while with yield'.split(' '));

function parameterLabel({ name, index }: { name: string; index: number }): string {
  return /^[A-Za-z_]\w*$/u.test(name) && !reservedParameters.has(name) && !/^arg\d+$/u.test(name) ? name : `arg${index}`;
}

/** A typed JS facade, derived from the same declarations as its interface.
 * The invoker checks the transport. Each scalar result retains the specific C
 * type checked by the generator, without wrapping or replacing the Promise. */
export function renderFunctionModule({ schema }: { schema: FunctionSchema }): string {
  const semantic = semanticInterface({ schema });
  const lines = semantic ? ['/** @type {readonly import("./functions.js").NativeCallbackName[]} */', `export const callbackNames = Object.freeze(${JSON.stringify(semantic.callbackNames)});`, ''] : [];
  lines.push(
    '/** @param {{ invoker: import("./functions.js").NativeInvoker }} options @returns {import("./functions.js").LowLevelFunctions} */',
    'export function createLowLevelFunctions({ invoker }) {',
    '  return {',
  );
  for (const [index, fn] of schema.functions.entries()) {
    const result = loweredReturn({ kind: fn.returnKind });
    const args = fn.parameters.map((_, index) => `arg${index}`);
    if (result.output) {
      args.unshift('out');
    }
    const returns = semantic?.functions[index]?.transport ?? jsType({ kind: result.kind });
    const invocation = `invoker.${returns}({ name: ${JSON.stringify(fn.name)}, args: [${args.join(', ')}] })`;
    const typed = semantic && returns !== 'void'
      ? `/** @type {ReturnType<import("./functions.js").LowLevelFunctions[${JSON.stringify(fn.name)}]>} */ (${invocation})`
      : invocation;
    lines.push(`    ${JSON.stringify(fn.name)}: (${args.join(', ')}) => ${typed},`);
  }
  lines.push('  };', '}', '');
  return lines.join('\n');
}
