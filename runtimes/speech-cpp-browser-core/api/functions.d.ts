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

export type CBool = CBuiltin<"bool">;
export type CChar = CBuiltin<"char">;
export type CDouble = CBuiltin<"double">;
export type CFloat = CBuiltin<"float">;
export type CInt = CBuiltin<"int">;
export type CInt64 = CLongLong;
export type CLong = CBuiltin<"long">;
export type CLongLong = CBuiltin<"long long">;
export type CSChar = CBuiltin<"signed char">;
export type CShort = CBuiltin<"short">;
export type CSizeT = CULong;
export type CSpeechAudioCallback = CPointer<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>;
export type CSpeechBicoreBufferCallbackV1 = CPointer<CFunction<[CULongLong, CULongLong], CVoid, "cdecl", false, true, undefined>>;
export type CSpeechDetection = CRecord<"speech_detection">;
export type CSpeechDeviceKind = CEnum<"speech_device_kind">;
export type CSpeechDialogue = CRecord<"speech_dialogue">;
export type CSpeechDialogueCallback = CPointer<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CQualified<CChar, "const">>, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>;
export type CSpeechDiarization = CRecord<"speech_diarization">;
export type CSpeechEnhancement = CRecord<"speech_enhancement">;
export type CSpeechLoadParams = CRecord<"speech_load_params">;
export type CSpeechLogCallback = CPointer<CFunction<[CSpeechLogLevel, CPointer<CQualified<CChar, "const">>, CPointer<CVoid>], CVoid, "cdecl", false, true, undefined>>;
export type CSpeechLogLevel = CEnum<"speech_log_level">;
export type CSpeechModel = CRecord<"speech_model">;
export type CSpeechModelInfo = CRecord<"speech_model_info">;
export type CSpeechOption = CEnum<"speech_option">;
export type CSpeechProgressCallback = CPointer<CFunction<[CDouble, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>;
export type CSpeechRequest = CRecord<"speech_request">;
export type CSpeechResult = CRecord<"speech_result">;
export type CSpeechStatus = CEnum<"speech_status">;
export type CSpeechStop = CEnum<"speech_stop">;
export type CSpeechTask = CEnum<"speech_task">;
export type CSpeechTranscription = CRecord<"speech_transcription">;
export type CSpeechType = CEnum<"speech_type">;
export type CSpeechVoiceParams = CRecord<"speech_voice_params">;
export type CUChar = CBuiltin<"unsigned char">;
export type CUInt = CBuiltin<"unsigned int">;
export type CUInt32 = CUInt;
export type CUInt64 = CULongLong;
export type CULong = CBuiltin<"unsigned long">;
export type CULongLong = CBuiltin<"unsigned long long">;
export type CUShort = CBuiltin<"unsigned short">;
export type CVoid = CBuiltin<"void">;

/** Public C API. Pointers and pointer-sized integers are normalized to bigint. */
export interface LowLevelFunctions {
  speech_api_version_major(): Promise<CNumber<number>>;
  speech_api_version_minor(): Promise<CNumber<number>>;
  speech_bicore_set_buffer_callback_v1(callback: NullableFnPtr<CFunction<[CULongLong, CULongLong], CVoid, "cdecl", false, true, undefined>>): Promise<void>;
  speech_detect(request: PointerArgument<CSpeechRequest>): Promise<CEnumValue<CSpeechStatus>>;
  speech_detection_end(detection: PointerArgument<CSpeechDetection>): Promise<CEnumValue<CSpeechStatus>>;
  speech_detection_ending(detection: PointerArgument<CQualified<CSpeechDetection, "const">>, end: PointerArgument<CDouble>): Promise<CNumber<number>>;
  speech_detection_free(detection: PointerArgument<CSpeechDetection>): Promise<void>;
  speech_detection_push(detection: PointerArgument<CSpeechDetection>, samples: PointerArgument<CQualified<CFloat, "const">>, n_samples: CNumber<bigint>): Promise<CEnumValue<CSpeechStatus>>;
  speech_detection_region(detection: PointerArgument<CQualified<CSpeechDetection, "const">>, index: CNumber<bigint>, start: PointerArgument<CDouble>, end: PointerArgument<CDouble>): Promise<CEnumValue<CSpeechStatus>>;
  speech_detection_region_count(detection: PointerArgument<CQualified<CSpeechDetection, "const">>): Promise<CNumber<bigint>>;
  speech_detection_speaking(detection: PointerArgument<CQualified<CSpeechDetection, "const">>, start: PointerArgument<CDouble>, kept: PointerArgument<CInt>): Promise<CNumber<number>>;
  speech_detection_start(request: PointerArgument<CQualified<CSpeechRequest, "const">>, sample_rate: CNumber<number>, detection: PointerArgument<CPointer<CSpeechDetection>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_device_count(): Promise<CNumber<bigint>>;
  speech_device_description(index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_device_get_kind(index: CNumber<bigint>, kind: PointerArgument<CSpeechDeviceKind>): Promise<CEnumValue<CSpeechStatus>>;
  speech_device_memory(index: CNumber<bigint>, total: PointerArgument<CULongLong>, free_bytes: PointerArgument<CULongLong>): Promise<CEnumValue<CSpeechStatus>>;
  speech_device_name(index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_dialogue_end(dialogue: PointerArgument<CSpeechDialogue>): Promise<CEnumValue<CSpeechStatus>>;
  speech_dialogue_free(dialogue: PointerArgument<CSpeechDialogue>): Promise<void>;
  speech_dialogue_push(dialogue: PointerArgument<CSpeechDialogue>, samples: PointerArgument<CQualified<CFloat, "const">>, n_samples: CNumber<bigint>): Promise<CEnumValue<CSpeechStatus>>;
  speech_dialogue_start(request: PointerArgument<CQualified<CSpeechRequest, "const">>, sample_rate: CNumber<number>, on_frame: NullableFnPtr<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CQualified<CChar, "const">>, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>, user_data: PointerArgument<CVoid>, dialogue: PointerArgument<CPointer<CSpeechDialogue>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_diarization_end(diarization: PointerArgument<CSpeechDiarization>): Promise<CEnumValue<CSpeechStatus>>;
  speech_diarization_free(diarization: PointerArgument<CSpeechDiarization>): Promise<void>;
  speech_diarization_push(diarization: PointerArgument<CSpeechDiarization>, samples: PointerArgument<CQualified<CFloat, "const">>, n_samples: CNumber<bigint>): Promise<CEnumValue<CSpeechStatus>>;
  speech_diarization_segment(diarization: PointerArgument<CQualified<CSpeechDiarization, "const">>, index: CNumber<bigint>, start: PointerArgument<CDouble>, end: PointerArgument<CDouble>, speaker: PointerArgument<CInt>): Promise<CEnumValue<CSpeechStatus>>;
  speech_diarization_segment_count(diarization: PointerArgument<CQualified<CSpeechDiarization, "const">>): Promise<CNumber<bigint>>;
  speech_diarization_settled(diarization: PointerArgument<CQualified<CSpeechDiarization, "const">>): Promise<CNumber<number>>;
  speech_diarization_speaking(diarization: PointerArgument<CQualified<CSpeechDiarization, "const">>, speaker: CNumber<number>, start: PointerArgument<CDouble>): Promise<CNumber<number>>;
  speech_diarization_start(request: PointerArgument<CQualified<CSpeechRequest, "const">>, sample_rate: CNumber<number>, diarization: PointerArgument<CPointer<CSpeechDiarization>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_diarize(request: PointerArgument<CSpeechRequest>): Promise<CEnumValue<CSpeechStatus>>;
  speech_enhance(request: PointerArgument<CSpeechRequest>, on_audio: NullableFnPtr<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>, user_data: PointerArgument<CVoid>): Promise<CEnumValue<CSpeechStatus>>;
  speech_enhancement_end(enhancement: PointerArgument<CSpeechEnhancement>): Promise<CEnumValue<CSpeechStatus>>;
  speech_enhancement_free(enhancement: PointerArgument<CSpeechEnhancement>): Promise<void>;
  speech_enhancement_push(enhancement: PointerArgument<CSpeechEnhancement>, samples: PointerArgument<CQualified<CFloat, "const">>, n_samples: CNumber<bigint>): Promise<CEnumValue<CSpeechStatus>>;
  speech_enhancement_start(request: PointerArgument<CQualified<CSpeechRequest, "const">>, sample_rate: CNumber<number>, on_audio: NullableFnPtr<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>, user_data: PointerArgument<CVoid>, enhancement: PointerArgument<CPointer<CSpeechEnhancement>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_last_error(): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_last_error_option(): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_load_params_free(params: PointerArgument<CSpeechLoadParams>): Promise<void>;
  speech_load_params_new(params: PointerArgument<CPointer<CSpeechLoadParams>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_load_params_set_device(params: PointerArgument<CSpeechLoadParams>, device: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_load_params_set_threads(params: PointerArgument<CSpeechLoadParams>, threads: CNumber<number>): Promise<CEnumValue<CSpeechStatus>>;
  speech_load_params_set_warmup(params: PointerArgument<CSpeechLoadParams>, warmup: CNumber<number>): Promise<CEnumValue<CSpeechStatus>>;
  speech_log_set(callback: NullableFnPtr<CFunction<[CSpeechLogLevel, CPointer<CQualified<CChar, "const">>, CPointer<CVoid>], CVoid, "cdecl", false, true, undefined>>, user_data: PointerArgument<CVoid>): Promise<void>;
  speech_model_free(model: PointerArgument<CSpeechModel>): Promise<void>;
  speech_model_get_info(model: PointerArgument<CQualified<CSpeechModel, "const">>, info: PointerArgument<CPointer<CSpeechModelInfo>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_architecture(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_basename(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_device(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_file_bytes(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<bigint>>;
  speech_model_info_finetune(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_frame_samples(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_free(info: PointerArgument<CSpeechModelInfo>): Promise<void>;
  speech_model_info_incremental(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_json(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_language(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_language_count(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<bigint>>;
  speech_model_info_layout(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_license(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_max_text_tokens(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<bigint>>;
  speech_model_info_meta_count(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<bigint>>;
  speech_model_info_meta_key(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_meta_value(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_name(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_open(path: PointerArgument<CQualified<CChar, "const">>, info: PointerArgument<CPointer<CSpeechModelInfo>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_option(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<CEnumValue<CSpeechOption>>;
  speech_model_info_option_choice(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_option_choice_count(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>): Promise<CNumber<bigint>>;
  speech_model_info_option_count(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<bigint>>;
  speech_model_info_option_default_bool(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>, value: PointerArgument<CInt>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_option_default_float(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>, value: PointerArgument<CDouble>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_option_default_int(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>, value: PointerArgument<CLongLong>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_option_default_string(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>, value: PointerArgument<CPointer<CQualified<CChar, "const">>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_option_has_default(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>): Promise<CNumber<number>>;
  speech_model_info_option_range(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>, minimum: PointerArgument<CDouble>, maximum: PointerArgument<CDouble>, minimum_exclusive: PointerArgument<CInt>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_option_required(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>): Promise<CNumber<number>>;
  speech_model_info_option_steers(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>): Promise<CNumber<number>>;
  speech_model_info_organization(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_sample_rate(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_size_label(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_source(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, repository: PointerArgument<CPointer<CQualified<CChar, "const">>>, revision: PointerArgument<CPointer<CQualified<CChar, "const">>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_speakers(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_takes(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, option: CEnumValue<CSpeechOption>): Promise<CNumber<number>>;
  speech_model_info_task(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CEnumValue<CSpeechTask>>;
  speech_model_info_text_tokens(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, text: PointerArgument<CQualified<CChar, "const">>, n_tokens: PointerArgument<CULong>): Promise<CEnumValue<CSpeechStatus>>;
  speech_model_info_threads(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_version(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_voice_codec(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_voice_count(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<bigint>>;
  speech_model_info_voice_description(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_voice_files(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_voice_gender(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_voice_language(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_voice_name(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_info_voice_recordings(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<number>>;
  speech_model_info_weight_bytes(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<CNumber<bigint>>;
  speech_model_info_weight_type(info: PointerArgument<CQualified<CSpeechModelInfo, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_model_load(path: PointerArgument<CQualified<CChar, "const">>, params: PointerArgument<CQualified<CSpeechLoadParams, "const">>, model: PointerArgument<CPointer<CSpeechModel>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_option_count(): Promise<CNumber<bigint>>;
  speech_option_from_name(name: PointerArgument<CQualified<CChar, "const">>, option: PointerArgument<CSpeechOption>): Promise<CEnumValue<CSpeechStatus>>;
  speech_option_name(option: CEnumValue<CSpeechOption>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_option_type(option: CEnumValue<CSpeechOption>): Promise<CEnumValue<CSpeechType>>;
  speech_quantize(model_path: PointerArgument<CQualified<CChar, "const">>, type: PointerArgument<CQualified<CChar, "const">>, out_path: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_cancel(request: PointerArgument<CSpeechRequest>): Promise<void>;
  speech_request_free(request: PointerArgument<CSpeechRequest>): Promise<void>;
  speech_request_new(model: PointerArgument<CSpeechModel>, request: PointerArgument<CPointer<CSpeechRequest>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_result(request: PointerArgument<CQualified<CSpeechRequest, "const">>): Promise<NullablePtr<CQualified<CSpeechResult, "const">>>;
  speech_request_set_audio(request: PointerArgument<CSpeechRequest>, samples: PointerArgument<CQualified<CFloat, "const">>, n_samples: CNumber<bigint>, sample_rate: CNumber<number>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_set_bool(request: PointerArgument<CSpeechRequest>, option: CEnumValue<CSpeechOption>, value: CNumber<number>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_set_float(request: PointerArgument<CSpeechRequest>, option: CEnumValue<CSpeechOption>, value: CNumber<number>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_set_int(request: PointerArgument<CSpeechRequest>, option: CEnumValue<CSpeechOption>, value: CNumber<bigint>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_set_progress(request: PointerArgument<CSpeechRequest>, on_progress: NullableFnPtr<CFunction<[CDouble, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>, user_data: PointerArgument<CVoid>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_set_string(request: PointerArgument<CSpeechRequest>, option: CEnumValue<CSpeechOption>, value: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_request_set_text(request: PointerArgument<CSpeechRequest>, text: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_result_language(result: PointerArgument<CQualified<CSpeechResult, "const">>, index: CNumber<bigint>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_result_language_count(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<CNumber<bigint>>;
  speech_result_samples(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<CNumber<bigint>>;
  speech_result_seed(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<CNumber<bigint>>;
  speech_result_segment(result: PointerArgument<CQualified<CSpeechResult, "const">>, index: CNumber<bigint>, start: PointerArgument<CDouble>, end: PointerArgument<CDouble>, text: PointerArgument<CPointer<CQualified<CChar, "const">>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_result_segment_count(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<CNumber<bigint>>;
  speech_result_segment_speaker(result: PointerArgument<CQualified<CSpeechResult, "const">>, index: CNumber<bigint>): Promise<CNumber<number>>;
  speech_result_stop(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<CEnumValue<CSpeechStop>>;
  speech_result_text(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_result_token(result: PointerArgument<CQualified<CSpeechResult, "const">>, index: CNumber<bigint>, start: PointerArgument<CDouble>, end: PointerArgument<CDouble>, text: PointerArgument<CPointer<CQualified<CChar, "const">>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_result_token_count(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<CNumber<bigint>>;
  speech_result_untimed(result: PointerArgument<CQualified<CSpeechResult, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_status_name(status: CEnumValue<CSpeechStatus>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_stop_name(stop: CEnumValue<CSpeechStop>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_synthesize(request: PointerArgument<CSpeechRequest>, on_audio: NullableFnPtr<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>, user_data: PointerArgument<CVoid>): Promise<CEnumValue<CSpeechStatus>>;
  speech_transcribe(request: PointerArgument<CSpeechRequest>): Promise<CEnumValue<CSpeechStatus>>;
  speech_transcription_end(transcription: PointerArgument<CSpeechTranscription>): Promise<CEnumValue<CSpeechStatus>>;
  speech_transcription_free(transcription: PointerArgument<CSpeechTranscription>): Promise<void>;
  speech_transcription_push(transcription: PointerArgument<CSpeechTranscription>, samples: PointerArgument<CQualified<CFloat, "const">>, n_samples: CNumber<bigint>): Promise<CEnumValue<CSpeechStatus>>;
  speech_transcription_result(transcription: PointerArgument<CQualified<CSpeechTranscription, "const">>): Promise<NullablePtr<CQualified<CSpeechResult, "const">>>;
  speech_transcription_start(request: PointerArgument<CQualified<CSpeechRequest, "const">>, sample_rate: CNumber<number>, transcription: PointerArgument<CPointer<CSpeechTranscription>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_transcription_text(transcription: PointerArgument<CQualified<CSpeechTranscription, "const">>): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_version(): Promise<NullablePtr<CQualified<CChar, "const">>>;
  speech_voice_add(model: PointerArgument<CSpeechModel>, name: PointerArgument<CQualified<CChar, "const">>, path: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_make(model_path: PointerArgument<CQualified<CChar, "const">>, reference_path: PointerArgument<CQualified<CChar, "const">>, voice_path: PointerArgument<CQualified<CChar, "const">>, params: PointerArgument<CQualified<CSpeechLoadParams, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_make_from(model_path: PointerArgument<CQualified<CChar, "const">>, voice: PointerArgument<CQualified<CSpeechVoiceParams, "const">>, voice_path: PointerArgument<CQualified<CChar, "const">>, params: PointerArgument<CQualified<CSpeechLoadParams, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_add_reference(params: PointerArgument<CSpeechVoiceParams>, path: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_add_voice(params: PointerArgument<CSpeechVoiceParams>, path: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_free(params: PointerArgument<CSpeechVoiceParams>): Promise<void>;
  speech_voice_params_keep_loudness(params: PointerArgument<CSpeechVoiceParams>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_new(params: PointerArgument<CPointer<CSpeechVoiceParams>>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_set_embedding(params: PointerArgument<CSpeechVoiceParams>, values: PointerArgument<CQualified<CFloat, "const">>, tokens: CNumber<bigint>, dim: CNumber<bigint>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_set_loudness(params: PointerArgument<CSpeechVoiceParams>, lufs: CNumber<number>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_set_speaker(params: PointerArgument<CSpeechVoiceParams>, speaker: CNumber<number>): Promise<CEnumValue<CSpeechStatus>>;
  speech_voice_params_set_transcript(params: PointerArgument<CSpeechVoiceParams>, text: PointerArgument<CQualified<CChar, "const">>): Promise<CEnumValue<CSpeechStatus>>;
}
export type NativeScalar = number | bigint;
export type NativeCall = {
  name: keyof LowLevelFunctions;
  args: readonly NativeScalar[];
};
export interface NativeInvoker {
  number(call: NativeCall): Promise<number>;
  bigint(call: NativeCall): Promise<bigint>;
  void(call: NativeCall): Promise<void>;
}
export function createLowLevelFunctions({ invoker }: { invoker: NativeInvoker }): LowLevelFunctions;

interface NativeRecords {
}
interface NativeConstants {
  "EINVAL": CNumber;
  "EIO": CNumber;
  "ENOENT": CNumber;
  "EOVERFLOW": CNumber;
  "EROFS": CNumber;
  "SEEK_CUR": CNumber;
  "SEEK_END": CNumber;
  "SEEK_SET": CNumber;
  "SPEECH_API_VERSION_MAJOR": CNumber;
  "SPEECH_API_VERSION_MINOR": CNumber;
  "SPEECH_CANCELLED": CEnumValue<CSpeechStatus>;
  "SPEECH_DEVICE_CPU": CEnumValue<CSpeechDeviceKind>;
  "SPEECH_DEVICE_GPU": CEnumValue<CSpeechDeviceKind>;
  "SPEECH_DEVICE_IGPU": CEnumValue<CSpeechDeviceKind>;
  "SPEECH_ERROR_DEVICE": CEnumValue<CSpeechStatus>;
  "SPEECH_ERROR_INTERNAL": CEnumValue<CSpeechStatus>;
  "SPEECH_ERROR_INVALID_ARGUMENT": CEnumValue<CSpeechStatus>;
  "SPEECH_ERROR_IO": CEnumValue<CSpeechStatus>;
  "SPEECH_ERROR_MODEL_FILE": CEnumValue<CSpeechStatus>;
  "SPEECH_ERROR_OUT_OF_MEMORY": CEnumValue<CSpeechStatus>;
  "SPEECH_ERROR_OUT_OF_RANGE": CEnumValue<CSpeechStatus>;
  "SPEECH_ERROR_UNSUPPORTED": CEnumValue<CSpeechStatus>;
  "SPEECH_LOG_DEBUG": CEnumValue<CSpeechLogLevel>;
  "SPEECH_LOG_ERROR": CEnumValue<CSpeechLogLevel>;
  "SPEECH_LOG_INFO": CEnumValue<CSpeechLogLevel>;
  "SPEECH_LOG_WARN": CEnumValue<CSpeechLogLevel>;
  "SPEECH_OK": CEnumValue<CSpeechStatus>;
  "SPEECH_OPT_BACKCHANNEL": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_BWE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_GUIDANCE_MODE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_MAX_T": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_MIN_T": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_MIN_T_INSTRUCTIONS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_MIN_T_TAG": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_MIN_T_VOICE_CAPTION": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_SCALE_INSTRUCTIONS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_SCALE_SPEAKER": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_SCALE_TAG": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_SCALE_TEXT": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CFG_SCALE_VOICE_CAPTION": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CHUNK_LEN": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CHUNK_RIGHT_CONTEXT": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CHUNK_SIZE_IN_SECONDS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CHUNK_SIZE_MS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CODE_PREDICTOR_DO_SAMPLE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CODE_PREDICTOR_TEMPERATURE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CODE_PREDICTOR_TOP_K": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CODE_PREDICTOR_TOP_P": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_CODEC_DECODER": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_DECODE_ON_CPU": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_DECODING": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_DO_SAMPLE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_DRAFT": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_DURATION_SCALE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_EOP_BIAS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_EXPERTS_ON_CPU": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_FIFO_LEN": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_GENDER": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_GUIDANCE_SCALE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_HOP_LENGTH_PORTION": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_INSTRUCTIONS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_KEEP_TAIL": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_KEYWORDS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_KEYWORDS_ALPHA": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_KEYWORDS_GUARD": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_LANGUAGE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_MAX_SECONDS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_MAX_SPEECH_DURATION_S": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_MIN_DURATION_OFF": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_MIN_DURATION_ON": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_MIN_SILENCE_DURATION_MS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_MIN_SPEECH_DURATION_MS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_NAME": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_OFFSET": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_ONSET": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_ORIGINAL_TEXT": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_OTHER_NAME": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_PAD_OFFSET": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_PAD_ONSET": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_PERSONA": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_PROMPT": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_RELATIONSHIP": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_REPETITION_PENALTY": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_RESCALE_K": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_RESCALE_SIGMA": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_RIGHT_CONTEXT_MS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SECONDS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SEED": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SITUATION": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEAK_FIRST": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEAKER_KV_MAX_LAYERS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEAKER_KV_MIN_T": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEAKER_KV_SCALE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEAKER_UNCOND_MODE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEAKERS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEECH_PAD_MS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPEED": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPKCACHE_LEN": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SPKCACHE_UPDATE_PERIOD": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_STEPS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_STREAMING_MODE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_SWAY_COEFF": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TAIL_MEAN_THRESHOLD": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TAIL_STD_THRESHOLD": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TAIL_WINDOW_SIZE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TEMPERATURE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_THRESHOLD": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TIMESTAMPS": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TOP_K": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TOP_P": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TRANSCRIPT_MODE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_TRUNCATION_FACTOR": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_VOICE": CEnumValue<CSpeechOption>;
  "SPEECH_OPT_VOICE_CAPTION": CEnumValue<CSpeechOption>;
  "SPEECH_STOP_CANCELLED": CEnumValue<CSpeechStop>;
  "SPEECH_STOP_COMPLETE": CEnumValue<CSpeechStop>;
  "SPEECH_STOP_MAX_SECONDS": CEnumValue<CSpeechStop>;
  "SPEECH_STOP_MODEL_LIMIT": CEnumValue<CSpeechStop>;
  "SPEECH_TASK_DETECTION": CEnumValue<CSpeechTask>;
  "SPEECH_TASK_DIALOGUE": CEnumValue<CSpeechTask>;
  "SPEECH_TASK_DIARIZATION": CEnumValue<CSpeechTask>;
  "SPEECH_TASK_ENHANCEMENT": CEnumValue<CSpeechTask>;
  "SPEECH_TASK_RECOGNITION": CEnumValue<CSpeechTask>;
  "SPEECH_TASK_SYNTHESIS": CEnumValue<CSpeechTask>;
  "SPEECH_TYPE_BOOL": CEnumValue<CSpeechType>;
  "SPEECH_TYPE_FLOAT": CEnumValue<CSpeechType>;
  "SPEECH_TYPE_INT": CEnumValue<CSpeechType>;
  "SPEECH_TYPE_STRING": CEnumValue<CSpeechType>;
}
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
  utf8(text: string): AllocatedPtr<CChar>;
  readUtf8(pointer: PointerArgument<CQualified<CChar, 'const'>>, maximum?: CNumber): string | null;
}
export interface NativeCallbackRegistry {
  addCallback(name: "speech_audio_callback", handler: (arg0: NullablePtr<CQualified<CFloat, "const">>, arg1: CNumber<bigint>, arg2: NullablePtr<CVoid>) => CNumber<number>): RegisteredFnPtr<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>;
  addCallback(name: "speech_bicore_buffer_callback_v1", handler: (arg0: CNumber<bigint>, arg1: CNumber<bigint>) => undefined): RegisteredFnPtr<CFunction<[CULongLong, CULongLong], CVoid, "cdecl", false, true, undefined>>;
  addCallback(name: "speech_dialogue_callback", handler: (arg0: NullablePtr<CQualified<CFloat, "const">>, arg1: CNumber<bigint>, arg2: NullablePtr<CQualified<CChar, "const">>, arg3: NullablePtr<CVoid>) => CNumber<number>): RegisteredFnPtr<CFunction<[CPointer<CQualified<CFloat, "const">>, CULong, CPointer<CQualified<CChar, "const">>, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>;
  addCallback(name: "speech_log_callback", handler: (arg0: CEnumValue<CSpeechLogLevel>, arg1: NullablePtr<CQualified<CChar, "const">>, arg2: NullablePtr<CVoid>) => undefined): RegisteredFnPtr<CFunction<[CSpeechLogLevel, CPointer<CQualified<CChar, "const">>, CPointer<CVoid>], CVoid, "cdecl", false, true, undefined>>;
  addCallback(name: "speech_progress_callback", handler: (arg0: CNumber<number>, arg1: NullablePtr<CVoid>) => CNumber<number>): RegisteredFnPtr<CFunction<[CDouble, CPointer<CVoid>], CInt, "cdecl", false, true, undefined>>;
  removeCallback(pointer: RegisteredCallback): void;
}

export type NativeCallbackName = "speech_audio_callback" | "speech_bicore_buffer_callback_v1" | "speech_dialogue_callback" | "speech_log_callback" | "speech_progress_callback";
export const callbackNames: readonly NativeCallbackName[];
