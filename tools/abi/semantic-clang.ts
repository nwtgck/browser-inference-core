import path from 'node:path';
import { decodeClangAst, type AstNode, type CSemanticType } from '#dto/shared';
import { analysisArguments, type Compilation } from './clang.js';
import { readClangJson } from './clang-json.js';

export type SemanticProbe = { key: string } & (
  | { kind: 'function' | 'type' | 'value'; name: string }
  | { kind: 'field'; record: string; field: string }
);

const probePrefix = 'BicoreSemanticProbe_';
const scopedName = /^(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*$/u;
const typeName = /^(?:(?:struct|class|union|enum) )?(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*$/u;
const memberPath = /^[A-Za-z_]\w*(?:\[0\])*(?:\.[A-Za-z_]\w*(?:\[0\])*)*$/u;
const locationOnlyTag = /\((?:unnamed|anonymous)(?:(?: struct| union| class| enum))? at /u;

function probeExpression({ probe }: { probe: SemanticProbe }): string {
  switch (probe.kind) {
  case 'function': case 'value':
    if (!scopedName.test(probe.name)) {
      throw new Error(`Invalid C declaration name for semantic probe ${probe.key}: ${probe.name}`);
    }
    return probe.name;
  case 'type':
    if (!typeName.test(probe.name)) {
      throw new Error(`Invalid C type name for semantic probe ${probe.key}: ${probe.name}`);
    }
    return probe.name;
  case 'field':
    if (!typeName.test(probe.record) || !memberPath.test(probe.field)) {
      throw new Error(`Invalid C field for semantic probe ${probe.key}: ${probe.record}.${probe.field}`);
    }
    return `((${probe.record} *)0)->${probe.field}`;
  default: {
    const exhaustive: never = probe;
    throw new Error(String(exhaustive));
  }
  }
}

function probeCompilerArguments({ compilation }: { compilation: Compilation }): string[] {
  const args = analysisArguments({ compilation });
  const source = args.findIndex(argument => path.resolve(compilation.directory, argument) === compilation.file);
  if (source < 0 || args.findLastIndex(argument => path.resolve(compilation.directory, argument) === compilation.file) !== source) {
    throw new Error(`Expected one compiler input for semantic type probes: ${compilation.file}`);
  }
  const extension = path.extname(compilation.file);
  const language = extension === '.c' ? 'c' : 'c++';
  if (!/\.(?:c|cc|cpp|cxx|C)$/u.test(extension)) {
    throw new Error(`Unsupported compiler input for semantic type probes: ${compilation.file}`);
  }
  // Retain explicit language selection from the original command. Clang
  // otherwise needs the old input's language to compile standard input.
  const explicitLanguage = args.slice(0, source).some(argument => argument.startsWith('-x'));
  args.splice(source, 1, ...(explicitLanguage ? ['-'] : ['-x', language, '-']));
  return [...args, '-Xclang', '-ast-dump=json', '-Xclang', `-ast-dump-filter=${probePrefix}`];
}

function canonicalTagName({ node, cxx }: { node: AstNode; cxx: boolean }): string {
  const spelling = node.type?.qualType;
  if (!spelling || !node.decl) {
    throw new Error(`Clang ${node.kind} has no declaration identity`);
  }
  if (spelling.includes('(anonymous namespace)')) {
    throw new Error(`C type from an anonymous namespace cannot identify a public declaration: ${spelling}`);
  }
  // Newer Clang can repeat the written tag prefix in a C++ RecordType or
  // EnumType, even for the same declaration. In C the prefix matters:
  // an anonymous typedef and an unrelated tag can share an identifier.
  return cxx ? spelling.replace(/^(?:struct|class|union|enum) /u, '') : spelling;
}

function ownedAnonymousTag({ node, cxx }: { node: AstNode; cxx: boolean }): string | undefined {
  if ((node.kind === 'RecordType' || node.kind === 'EnumType') && locationOnlyTag.test(canonicalTagName({ node, cxx }))) {
    return node.decl?.id;
  }
  switch (node.kind) {
  case 'TypedefDecl': case 'TypeOfExprType': case 'ElaboratedType': case 'TypedefType':
  case 'ConstantArrayType': case 'IncompleteArrayType': case 'QualType': case 'ParenType':
    for (const child of node.inner ?? []) {
      if (!isTypeNode({ node: child })) {
        continue;
      }
      const tag = ownedAnonymousTag({ node: child, cxx });
      if (tag !== undefined) {
        return tag;
      }
    }
    break;
  }
  return undefined;
}

function isTypeNode({ node }: { node: AstNode }): boolean {
  return node.kind.endsWith('Type');
}

type Qualifier = Extract<CSemanticType, { kind: 'qualified' }>['qualifiers'][number];

function qualify({ qualifiers, target }: { qualifiers: Qualifier[]; target: CSemanticType }): CSemanticType {
  switch (target.kind) {
  case 'array':
    return { ...target, element: qualify({ qualifiers, target: target.element }) };
  case 'qualified':
    return qualify({ qualifiers: [...qualifiers, ...target.qualifiers], target: target.target });
  default:
    return { kind: 'qualified', qualifiers: [...new Set(qualifiers)].sort(), target };
  }
}

function unqualifiedParameter({ type }: { type: CSemanticType }): CSemanticType {
  // Top-level parameter qualification belongs to the local value in the
  // callee. It doesn't participate in C or C++ function type identity.
  switch (type.kind) {
  case 'qualified': return type.target;
  default: return type;
  }
}

const tagKind = { RecordType: 'record', EnumType: 'enum' } as const;

function typeIdentity({ node, anonymous, cxx }: { node: AstNode; anonymous: ReadonlyMap<string, string>; cxx: boolean }): CSemanticType {
  const children = (node.inner ?? []).filter(child => isTypeNode({ node: child }));
  const resolve = ({ index }: { index: number }): CSemanticType => {
    const child = children[index];
    if (!child) {
      throw new Error(`Clang ${node.kind} has no child type at ${index}`);
    }
    return typeIdentity({ node: child, anonymous, cxx });
  };
  switch (node.kind) {
  case 'TypedefDecl': case 'TypeOfExprType': case 'TypeOfType': case 'DecltypeType':
  case 'ElaboratedType': case 'ParenType': case 'TypedefType': case 'SubstTemplateTypeParmType':
    return resolve({ index: 0 });
  case 'AdjustedType': case 'DecayedType':
    return resolve({ index: 1 });
  case 'AttributedType':
    // A second child, if present, is the compiler's distinct effective
    // type. Unsupported effective qualifiers still fail below.
    return resolve({ index: children.length === 1 ? 0 : 1 });
  case 'BuiltinType': {
    const name = node.type?.qualType;
    if (!name) {
      throw new Error('Clang builtin has no type name');
    }
    return { kind: 'builtin', name };
  }
  case 'RecordType': case 'EnumType': {
    let name = canonicalTagName({ node, cxx });
    if (locationOnlyTag.test(name)) {
      const owner = node.decl === undefined ? undefined : anonymous.get(node.decl.id);
      if (!owner) {
        throw new Error(`Anonymous C declaration has no stable field or typedef identity: ${name}`);
      }
      name = owner;
    }
    return { kind: tagKind[node.kind], name };
  }
  case 'QualType': {
    const qualifiers: Qualifier[] = [];
    for (const qualifier of node.qualifiers?.split(' ') ?? []) {
      switch (qualifier) {
      case 'const': case 'volatile': case 'restrict':
        qualifiers.push(qualifier);
        break;
      case '__restrict': case '__restrict__':
        qualifiers.push('restrict');
        break;
      default: throw new Error(`Unsupported public compiler type qualifier: ${node.qualifiers}`);
      }
    }
    if (!qualifiers.length) {
      throw new Error('Clang QualType has no qualifiers');
    }
    return qualify({ qualifiers, target: resolve({ index: 0 }) });
  }
  case 'PointerType': return { kind: 'pointer', target: resolve({ index: 0 }) };
  case 'LValueReferenceType': return { kind: 'lvalue_reference', target: resolve({ index: 0 }) };
  case 'RValueReferenceType': return { kind: 'rvalue_reference', target: resolve({ index: 0 }) };
  case 'ConstantArrayType': {
    if (node.size === undefined || !Number.isSafeInteger(node.size) || node.size < 0) {
      throw new Error(`Clang constant array has no representable length: ${node.type?.qualType}`);
    }
    return { kind: 'array', length: node.size, element: resolve({ index: 0 }) };
  }
  case 'IncompleteArrayType': return { kind: 'array', element: resolve({ index: 0 }) };
  case 'FunctionProtoType': case 'FunctionNoProtoType': {
    if (!node.cc) {
      throw new Error(`Clang function type has no calling convention: ${node.type?.qualType}`);
    }
    const parameters = children.slice(1).map(child => unqualifiedParameter({ type: typeIdentity({ node: child, anonymous, cxx }) }));
    let exceptionSpec: string | undefined;
    if (node.exceptionSpec !== undefined && !node.type?.qualType.endsWith(' noexcept(false)')) {
      if (!node.type?.qualType.endsWith(' noexcept') && !node.type?.qualType.endsWith(' noexcept(true)')) {
        throw new Error(`Unsupported public compiler exception specification: ${node.type?.qualType}`);
      }
      exceptionSpec = 'noexcept';
    }
    return {
      kind: 'function',
      convention: node.cc,
      variadic: node.variadic === true,
      prototype: node.kind === 'FunctionProtoType',
      result: resolve({ index: 0 }),
      parameters,
      ...(exceptionSpec === undefined ? {} : { exceptionSpec }),
    };
  }
  default: throw new Error(`Unsupported public compiler type node ${node.kind}: ${node.type?.qualType}`);
  }
}

function fieldOwners({ probes }: { probes: readonly SemanticProbe[] }): string[] {
  const owners = new Set<string>();
  for (const probe of probes) {
    switch (probe.kind) {
    case 'field':
      owners.add(probe.record);
      break;
    case 'function': case 'type': case 'value': break;
    default: {
      const exhaustive: never = probe;
      throw new Error(String(exhaustive));
    }
    }
  }
  return [...owners];
}

/** Ask the actual target compiler for structured types without editing the
 * translation unit. Decl IDs are used only within this invocation, to bind
 * anonymous nested tags to the stable owning record and field path. */
export async function inspectSemanticTypes({ compilation, probes }: {
  compilation: Compilation; probes: readonly SemanticProbe[];
}): Promise<Map<string, CSemanticType>> {
  if (!probes.length) {
    return new Map();
  }
  if (/["\\\r\n]/u.test(compilation.file)) {
    throw new Error(`Unsupported compiler input path for a semantic probe: ${compilation.file}`);
  }
  if (new Set(probes.map(probe => probe.key)).size !== probes.length) {
    throw new Error('Duplicate compiler semantic probe keys');
  }
  const owners = fieldOwners({ probes });
  const declarations = [
    ...probes.map(probe => probeExpression({ probe })),
    ...owners,
  ].map((expression, index) => `typedef __typeof__(${expression}) ${probePrefix}${index};`);
  const input = [
    `#include "${compilation.file}"`,
    '#pragma clang diagnostic ignored "-Wdeprecated-declarations"',
    '#ifdef __cplusplus',
    `typedef int ${probePrefix}language;`,
    '#else',
    `typedef char ${probePrefix}language;`,
    '#endif',
    ...declarations,
    '',
  ].join('\n');
  const nodes = new Map<string, AstNode>();
  await readClangJson({
    command: compilation.command,
    args: probeCompilerArguments({ compilation }),
    cwd: compilation.directory,
    input,
    onDocument: ({ input: document }) => {
      const node = decodeClangAst({ input: document });
      if (node.kind !== 'TypedefDecl' || !node.name?.startsWith(probePrefix) || nodes.has(node.name)) {
        throw new Error(`Unexpected Clang semantic probe declaration: ${node.kind} ${node.name}`);
      }
      nodes.set(node.name, node);
    },
  });
  const language = nodes.get(`${probePrefix}language`)?.type?.qualType;
  if (language !== 'int' && language !== 'char') {
    throw new Error('Clang did not report its C or C++ analysis language');
  }
  const cxx = language === 'int';

  function nodeAt({ index, key }: { index: number; key: string }): AstNode {
    const node = nodes.get(`${probePrefix}${index}`);
    if (!node) {
      throw new Error(`Missing compiler semantic type for ${key}`);
    }
    return node;
  }
  const found = probes.map((probe, index) => ({ probe, node: nodeAt({ index, key: probe.key }) }));
  const anonymous = new Map<string, string>();
  const ownerNames = new Map<string, string>();
  for (const [index, record] of owners.entries()) {
    const type = typeIdentity({ node: nodeAt({ index: probes.length + index, key: record }), anonymous, cxx });
    switch (type.kind) {
    case 'record':
      ownerNames.set(record, type.name);
      break;
    default: throw new Error(`Invalid field owner type: ${record}`);
    }
  }
  for (const { node, probe } of found) {
    switch (probe.kind) {
    case 'field': {
      const id = ownedAnonymousTag({ node, cxx });
      if (id === undefined) {
        continue;
      }
      const name = ownerNames.get(probe.record);
      if (!name) {
        throw new Error(`Missing semantic field owner: ${probe.record}`);
      }
      const owner = name + '.' + probe.field.replaceAll('[0]', '');
      const previous = anonymous.get(id);
      if (previous === undefined || owner < previous) {
        anonymous.set(id, owner);
      }
      break;
    }
    case 'function': case 'type': case 'value': break;
    default: {
      const exhaustive: never = probe;
      throw new Error(String(exhaustive));
    }
    }
  }
  return new Map(found.map(({ probe, node }) => {
    try {
      const type = typeIdentity({ node, anonymous, cxx });
      if (probe.kind === 'function' && type.kind !== 'function') {
        throw new Error('Expected a compiler function type');
      }
      return [probe.key, type];
    } catch (cause) {
      throw new Error(`Cannot resolve compiler type for ${probe.key}: ${String(cause)}`, { cause });
    }
  }));
}
