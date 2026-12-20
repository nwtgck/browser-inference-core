# Browser Inference Core

This package contains independently built llama.cpp, stable-diffusion.cpp and speech.cpp
browser runtimes, generated declarations, schemas, license notices and build
provenance. Applications choose a profile and create each native module separately.

## Import paths

| Public path | Contents |
| --- | --- |
| `browser-inference-core/llama-cpp/host` | Typed llama module creation, schema attachment and read-only file mounting |
| `browser-inference-core/stable-diffusion-cpp/host` | Typed image module attachment and read-only file mounting |
| `browser-inference-core/speech-cpp/host` | Typed speech module attachment and read-only file mounting |
| `browser-inference-core/<runtime>/host/abi` | Native pointer conversion and the generic ABI caller |
| `browser-inference-core/<runtime>/api/functions` | Generated function declarations and typed JavaScript factory |
| `browser-inference-core/<runtime>/api/schema.mjs` | ABI catalog indexed by the compiled target fingerprint |
| `browser-inference-core/<runtime>/profiles/<profile>/<variant>/core.mjs` | Module factory and the declarations for that exact compiled variant |
| `browser-inference-core/<runtime>/profiles/<profile>/<variant>/core.wasm` | Matching WebAssembly binary |
| `browser-inference-core/llama-cpp/profiles/<profile>/<variant>/model-graph-v1.functions` | Synchronous model graph extension declarations |
| `browser-inference-core/llama-cpp/profiles/<profile>/<variant>/q8-diagnostic-v1.functions` | Optional profiling-target diagnostic declarations |
| `browser-inference-core/llama-cpp/api/extensions` | Always available ModelGraphNativeExports and Q8DiagnosticFunctions types; check the target capability before calling |
| `browser-inference-core/manifest.json` | Complete package identities and links to each runtime manifest |

Replace `<runtime>` with `llama-cpp`, `stable-diffusion-cpp` or `speech-cpp`. Select an actual
profile listed in its manifest and either the `browser` or `test` variant.
Keep the module, WebAssembly binary and schema from the same artifact commit.

Use `browser` for application performance measurements. The `test` variant enables
assertions and Node.js support. For non-Asyncify profiles, its final Release link
uses `-O1` to shorten builds. This can increase test Wasm size and affect startup
and throughput. C and C++ compilation keeps its usual optimization settings.

The generated host types preserve the C types for function calls and memory
operations. `allocRecord` returns a pointer to the named record. `getField`,
`setField` and `fieldAddress` check the record, pointer and field as a group.
Use `fieldAddress` to access a compound field. Pointers returned by C can be
`0n`, so check them before passing them to helpers that access memory.
`allocPointer<T>()` creates a zeroed `T*` slot and returns its `T**` address for
a native output parameter. Use `readPointer` and `writePointer` to access the
data pointer in the slot. `free` accepts a host allocation such as the slot. Follow
the C API's release rules for native handles and pointers returned by C. The
caller tracks when each value is safe to release and which core owns it.

Register a callback with `core.addCallback(name, handler)` using a supported C
typedef name from the generated declarations. The returned function pointer
belongs to that core's table. Use `core.removeCallback(pointer)` after native
code has stopped referencing it.

Types are local to each runtime. `host/abi` provides the explicit low-level
interface for working with raw ABI values and dynamic schemas.

## llama.cpp

```js
import { createCore, mountReadOnlyFile } from 'browser-inference-core/llama-cpp/host';

const core = await createCore({ profile: 'cpu-wasm32', variant: 'browser' });
```

`createCore` retains the native module type for the selected profile and selects
the appropriate suspension mechanism. `mountReadOnlyFile` attaches caller-owned
synchronous random-access storage. The application supplies the model, serializes
native operations, and releases native handles before unmounting their sources.

## stable-diffusion.cpp

```js
import createModule from 'browser-inference-core/stable-diffusion-cpp/profiles/webgpu-wasm32-jspi/browser/core.mjs';
import { attachCore, schema } from 'browser-inference-core/stable-diffusion-cpp/host';

const module = await createModule();
const core = attachCore(module, schema, { suspension: 'jspi' });
```

Choose `suspension: 'asyncify'` when attaching an Asyncify module; the host waits
for the Emscripten completion contract. A JavaScript Promise Integration (JSPI)
profile uses `jspi`. Browser support and an appropriate WebGPU device remain
requirements of the selected profile.

The application owns model files, generation parameters, context lifetime,
callbacks, cancellation, output conversion and Worker messages. Native modules
and upstream version pins remain independent between the runtimes.

## speech.cpp

```js
import createModule from 'browser-inference-core/speech-cpp/profiles/webgpu-wasm32-jspi/browser/core.mjs';
import { attachCore, schema } from 'browser-inference-core/speech-cpp/host';

const module = await createModule();
const core = attachCore(module, schema, { suspension: 'jspi' });
```

The speech runtime exposes the upstream `speech_*` C API, including the Haru
conversation API. It requires a desktop browser with WebGPU, Wasm SIMD and JSPI
support. Model files are supplied by the application and are never bundled.

Use a typed output slot when a function writes a native pointer for the caller.

```ts
import type { CSpeechModel } from 'browser-inference-core/speech-cpp/api/functions';

const path = core.utf8('/models/speech.gguf');
const output = core.allocPointer<CSpeechModel>();
try {
  const status = await core.api.speech_model_load(path, 0n, output);
  const model = core.readPointer(output);
  if (status === core.constant('SPEECH_OK') && model !== 0n) {
    await core.api.speech_model_free(model);
  }
} finally {
  core.free(output);
  core.free(path);
}
```

Compilation and ABI checks do not establish real-model browser inference;
consult the manifest's validation fields for measured evidence.

## Artifact layout and provenance

The format-6 root manifest binds root files and all three runtime manifests. Each
runtime manifest owns its complete payload inventory; together they cover the
payload tree. Physical runtime files live under
`runtimes/llama-cpp-browser-core/`, `runtimes/stable-diffusion-cpp-browser-core/` and
`runtimes/speech-cpp-browser-core/`; each
retains its own format-2 manifest and validation scope. ABI-3 catalogs select
target metadata by the compiled native fingerprint; each profile also includes
its target metadata in `abi.json`. Use the public import
paths above when consuming modules and types.

Published packages include `browser-inference-core-artifact-integrity.yaml` at
their physical root. Its exact bytes are attested by the source repository's
`build.yml` workflow. The YAML contains the complete root JSON manifest and a
SHA-256 (Secure Hash Algorithm, 256-bit) fingerprint of the committed source and
recursive submodules, with an inline Bash reproduction recipe. It is separately
bound to the root manifest rather than included in its own embedded inventory.

Verify the YAML before trusting its contents or running its recipe:

```sh
gh attestation verify /path/to/package/browser-inference-core-artifact-integrity.yaml \
  --repo nwtgck/browser-inference-core \
  --signer-workflow nwtgck/browser-inference-core/.github/workflows/build.yml \
  --deny-self-hosted-runners
```

Choose the repository and signer you independently expect; forks have different
identities. Verify the root manifest and every runtime payload against the signed
inventory afterwards. The source repository's `docs/artifact-integrity.md`
describes complete verification and offline signature-bundle preservation. Local
development assemblies can omit this publication envelope.

The source repository and build tools are maintained separately from this runtime
package. Pin the exact artifact commit emitted by the source repository's successful
publication workflow. Compilation, synthetic browser checks and real-model
inference are distinct evidence; consult the recorded validation fields.
