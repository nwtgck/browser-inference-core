import type { LowLevelFunctions, NativeCallbackRegistry, NativeMemory } from '../api/functions.js';
import type { ModuleByProfile, Profile, Variant } from './profiles.js';
import type { AbiSchema } from './abi.js';
export { createAbiCaller, selectAbiSchema, toNativePointer, fromNativePointer, toEmscriptenPointer, fromEmscriptenPointer } from './abi.js';
export type { ModuleByProfile, FactoryByProfile, CoreFactory, Profile, Variant } from './profiles.js';
export interface CoreModuleOptions extends Record<string, unknown> {
  /** WebGPU browser variants only. Opaque host handle; no WebGPU types dependency. */
  hostNavigator?: { readonly gpu?: object };
}
export interface CoreModule {
  HEAPU8: Uint8Array;
  FS: object;
  addFunction<Args extends (number | bigint)[]>(callback: (...args: Args) => number | bigint | void, signature: string): number | bigint;
  removeFunction(pointer: number | bigint): void;
}
export interface Core<Module extends CoreModule = CoreModule> extends NativeMemory, NativeCallbackRegistry {
  module: Module;
  api: LowLevelFunctions;
  schema: AbiSchema;
  readonly busy: boolean;
  pointerBytes: number;
}
export function createCore<P extends Profile, V extends Variant = 'browser'>(options: {
  profile: P;
  variant?: V;
  baseURL?: URL | string;
  moduleOptions?: CoreModuleOptions;
}): Promise<Core<ModuleByProfile[P][V]>>;
export function attachCore<Module extends CoreModule>(module: Module, schema: object, options: { suspension: 'direct' | 'jspi' | 'asyncify' }): Core<Module>;
export function mountReadOnlyFile(core: Core, path: string, source: {
  size: number;
  read(destination: Uint8Array, offset: number): number;
}, options?: { maxChunkBytes?: number }): { path: string; remove(): void };
export const schema: object;
