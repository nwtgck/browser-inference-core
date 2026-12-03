/** This prelude is emitted inside each runtime's own declarations. */
export const cTypePrelude = `\
declare const cType: unique symbol;
declare const dataPointer: unique symbol;
declare const functionPointer: unique symbol;
declare const registeredCallback: unique symbol;
declare const enumValue: unique symbol;

type CBuiltin<Name extends string> = { readonly [cType]: readonly ['builtin', Name] };
type CRecord<Name extends string> = { readonly [cType]: readonly ['record', Name] };
type CEnum<Name extends string> = { readonly [cType]: readonly ['enum', Name] };
export type CPointer<T> = { readonly [cType]: readonly ['pointer', T] };
export type CArray<T, Length extends number | undefined> = { readonly [cType]: readonly ['array', T, Length] };
export type CReference<T, Kind extends 'lvalue' | 'rvalue'> = { readonly [cType]: readonly ['reference', Kind, T] };
export type CFunction<Parameters extends readonly unknown[], Result, Convention extends string, Variadic extends boolean, Prototype extends boolean, Exception extends string | undefined> = {
  readonly [cType]: readonly ['function', Parameters, Result, Convention, Variadic, Prototype, Exception];
};
type CQualifier = 'const' | 'volatile' | 'restrict';
export type CQualified<T, Qualifiers extends CQualifier> = { readonly [cType]: readonly ['qualified', T, Qualifiers] };
type Unqualified<T> = T extends CQualified<infer Target, CQualifier> ? Target : T;
type QualifiersOf<T> = T extends CQualified<unknown, infer Qualifiers> ? Qualifiers : never;
type StorageQualifiers<T> = QualifiersOf<T> | (Unqualified<T> extends CArray<infer Element, number | undefined> ? StorageQualifiers<Element> : never);
type Qualified<T, Qualifiers extends CQualifier> = [Qualifiers] extends [never] ? T : CQualified<T, Qualifiers>;

// The shared spelling of this marker also excludes addresses from another
// runtime's numeric inputs. The address and descriptor identities are local.
type DataAddress<Const extends boolean, Volatile extends boolean, Restrict extends boolean> = bigint & {
  readonly __bicoreNativeValue: 'data_pointer';
  readonly [dataPointer]: { readonly const: Const; readonly volatile: Volatile; readonly restrict: Restrict };
};
export type DataPointer = DataAddress<boolean, boolean, boolean>;
export type WritableDataPointer = DataAddress<false, boolean, boolean>;
export type Ptr<T> = DataAddress<'const' extends StorageQualifiers<T> ? true : false, 'volatile' extends StorageQualifiers<T> ? true : false, 'restrict' extends StorageQualifiers<T> ? true : false> & {
  readonly [dataPointer]: { readonly target: (value: T) => T };
};
export type NullablePtr<T> = Ptr<T> | 0n;

type PointerQualificationSets = [never] | ['const'] | ['volatile'] | ['restrict'] | ['const' | 'volatile'] | ['const' | 'restrict'] | ['volatile' | 'restrict'] | [CQualifier];
type QualifiedPointer<T, Qualifiers extends CQualifier, Choices extends [CQualifier] = PointerQualificationSets> =
  Choices extends [infer Candidate extends CQualifier] ? [Candidate] extends [Qualifiers] ? Ptr<Qualified<T, Candidate>> : never : never;
type VoidArgument<Qualifiers extends CQualifier> = DataAddress<'const' extends Qualifiers ? boolean : false, 'volatile' extends Qualifiers ? boolean : false, 'restrict' extends Qualifiers ? boolean : false>;
export type NonNullPointerArgument<T> = Ptr<T> | (Unqualified<T> extends CVoid
  ? VoidArgument<QualifiersOf<T>>
  : QualifiedPointer<Unqualified<T>, QualifiersOf<T>>);
export type PointerArgument<T> = NonNullPointerArgument<T> | 0n;

export type FnPtr<T> = bigint & {
  readonly __bicoreNativeValue: 'function_pointer';
  readonly [functionPointer]: (value: T) => T;
};
export type NullableFnPtr<T> = FnPtr<T> | 0n;
export type RegisteredCallback = bigint & {
  readonly __bicoreNativeValue: 'function_pointer';
  readonly [registeredCallback]: true;
};
export type RegisteredFnPtr<T> = FnPtr<T> & RegisteredCallback;
export type CNumber<T extends number | bigint = number> = T & { readonly __bicoreNativeValue?: never };
export type CEnumValue<T, Representation extends number | bigint = number> = CNumber<Representation> & {
  readonly [enumValue]: (value: T) => T;
};
`;
