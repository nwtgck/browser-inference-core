export type SemanticHostRecord = {
  name: string;
  pointer: string;
  readonlyPointer: string;
  fields: readonly {
    name: string;
    read: string | undefined;
    write: string | undefined;
    address: string;
    readonlyAddress: string;
  }[];
};

export function renderSemanticHost({ records, constants }: {
  records: readonly SemanticHostRecord[];
  constants: Readonly<Record<string, string>>;
}): string {
  const lines = ['interface NativeRecords {'];
  for (const record of records) {
    lines.push(`  ${JSON.stringify(record.name)}: {`, `    pointer: ${record.pointer};`, `    readonlyPointer: ${record.readonlyPointer};`, '    fields: {');
    for (const field of record.fields) {
      lines.push(`      ${JSON.stringify(field.name)}: { read: ${field.read ?? 'never'}; write: ${field.write ?? 'never'}; address: ${field.address}; readonlyAddress: ${field.readonlyAddress} };`);
    }
    lines.push('    };', '  };');
  }
  lines.push('}', 'interface NativeConstants {');
  for (const [name, type] of Object.entries(constants)) {
    lines.push(`  ${JSON.stringify(name)}: ${type};`);
  }
  lines.push('}', `\
export type NativeConstantName = keyof NativeConstants;
export type NativeRecordName = keyof NativeRecords;
type Fields<RecordName extends NativeRecordName> = NativeRecords[RecordName]['fields'];
type FieldOperation = 'address' | 'readonlyAddress' | 'read' | 'write';
type FieldValue<Field, Operation extends FieldOperation> = Operation extends keyof Field ? Field[Operation] : never;
type RecordPointer<RecordName extends NativeRecordName> = NativeRecords[RecordName]['pointer'];
type ReadonlyRecordPointer<RecordName extends NativeRecordName> = NativeRecords[RecordName]['readonlyPointer'];

// Form tuples per record and field before combining them. Independent unions
// would permit a name to be paired with another record's pointer or field.
type FieldArguments<Operation extends Exclude<FieldOperation, 'readonlyAddress'>> = {
  [RecordName in NativeRecordName]: {
    [FieldName in keyof Fields<RecordName>]: FieldValue<Fields<RecordName>[FieldName], Operation> extends never ? never
      : Operation extends 'write'
        ? [record: RecordName, pointer: RecordPointer<RecordName>, field: FieldName, value: FieldValue<Fields<RecordName>[FieldName], Operation>]
        : [record: RecordName, pointer: RecordPointer<RecordName> | ReadonlyRecordPointer<RecordName>, field: FieldName];
  }[keyof Fields<RecordName>];
}[NativeRecordName];

type FieldResult<Args, Operation extends FieldOperation> = Args extends [infer RecordName extends NativeRecordName, unknown, infer FieldName]
  ? FieldName extends keyof Fields<RecordName> ? FieldValue<Fields<RecordName>[FieldName], Operation> : never
  : never;
type FieldAddress<Args> = Args extends [infer RecordName extends NativeRecordName, infer Pointer, unknown]
  ? FieldResult<Args, [Pointer] extends [RecordPointer<RecordName>] ? 'address' : 'readonlyAddress'>
  : never;

/** C types that a data pointer may point to, including pointer objects. */
export type CDataPointee = CBuiltin<string> | CRecord<string> | CEnum<string> | CPointer<unknown> | {
  readonly [cType]: readonly ['array', CDataPointee, number | undefined] | readonly ['qualified', CDataPointee, CQualifier];
};
type ReadablePointerSlot<T> = Ptr<CPointer<T>> | Ptr<CQualified<CPointer<T>, 'const'>>;
declare const allocatedPointer: unique symbol;
export type AllocationPointer = DataPointer & { readonly [allocatedPointer]: true };
export type AllocatedPtr<T> = Ptr<T> & AllocationPointer;

/** Memory helpers over the generated runtime's C declarations. */
export interface NativeMemory<Buffer extends ArrayBufferLike = ArrayBufferLike> {
  constant<Name extends NativeConstantName>(name: Name): NativeConstants[Name];
  alloc(bytes: CNumber<number | bigint>): AllocatedPtr<CVoid>;
  free(pointer: AllocationPointer | 0n): void;
  recordSize(name: NativeRecordName): number;
  recordAlignment(name: NativeRecordName): number;
  allocRecord<Name extends NativeRecordName>(name: Name): RecordPointer<Name> & AllocationPointer;
  allocPointer<T extends CDataPointee>(): AllocatedPtr<CPointer<T>>;
  readPointer<T extends CDataPointee>(slot: ReadablePointerSlot<T>): NullablePtr<T>;
  writePointer<T extends CDataPointee>(slot: Ptr<CPointer<T>>, value: PointerArgument<NoInfer<T>>): void;
  fieldAddress<Args extends FieldArguments<'address'>>(...args: Args): FieldAddress<Args>;
  getField<Args extends FieldArguments<'read'>>(...args: Args): FieldResult<Args, 'read'>;
  setField(...args: FieldArguments<'write'>): void;
  bytes(pointer: WritableDataPointer, length: CNumber<number | bigint>): Uint8Array<Buffer>;
  /** Copy data, including const borrowed results, before its native lifetime ends. */
  copyBytes(pointer: DataPointer, length: CNumber<number | bigint>): Uint8Array<ArrayBuffer>;
  utf8(text: string): AllocatedPtr<CChar>;
  readUtf8(pointer: PointerArgument<CQualified<CChar, 'const'>>, maximum?: CNumber): string | null;
}
`);
  return lines.join('\n');
}
