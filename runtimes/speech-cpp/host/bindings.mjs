import { attachAbiCore } from './abi.mjs';

export function attachCore(module, schema, { suspension, createApi, callbackNames }) {
  return attachAbiCore({ module, schema, suspension, createApi, callbackNames });
}
