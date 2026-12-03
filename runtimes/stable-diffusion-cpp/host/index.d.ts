import type { LowLevelFunctions, NativeCallbackRegistry, NativeMemory } from '../api/functions.js';
import type { CoreModule } from './profiles.js';
import type { AbiSchema } from './abi.js';
export { createAbiCaller, selectAbiSchema, toNativePointer, fromNativePointer, toEmscriptenPointer, fromEmscriptenPointer } from './abi.js';
export type { CoreModule, ModuleByProfile, FactoryByProfile, CoreFactory, Profile, Variant } from './profiles.js';
export interface Core<Module extends CoreModule = CoreModule> extends NativeMemory<ArrayBuffer>, NativeCallbackRegistry {
  module: Module;
  api: LowLevelFunctions;
  schema: AbiSchema;
  readonly busy: boolean;
  pointerBytes: number;
}
export function attachCore<Module extends CoreModule>(module: Module, schema: object, options: { suspension: 'direct' | 'jspi' | 'asyncify' }): Core<Module>;
export function mountReadOnlyFile(core: Core, path: string, source: {
  size: number;
  read(destination: Uint8Array, offset: number): number;
}, options?: { maxChunkBytes?: number }): { path: string; remove(): void };
export const schema: object;
