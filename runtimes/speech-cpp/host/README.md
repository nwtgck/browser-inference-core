# Thin speech host bindings (ABI 3)

Import `attachCore`, `schema`, and `mountReadOnlyFile` from
`browser-inference-core/speech-cpp/host`. Instantiate the selected
`profiles/webgpu-wasm32-jspi/browser/core.mjs` factory, then call
`attachCore(module, schema, { suspension: 'jspi' })`. The browser profile targets
desktop Chrome with WebGPU, Wasm32 SIMD, and JavaScript Promise Integration.
It does not require memory64.

Type-only `CoreFactory` and `FactoryByProfile` exports derive from the packaged
module factories, so dynamic loaders can use their actual option and result
types without importing a particular profile path.

Pass an optional `hostNavigator` to a module factory to supply its WebGPU
interface. Each invocation captures its own navigator for later device requests.
Omitting this option uses `globalThis.navigator`. A host running multiple models
in one worker can use separate forwarding facades to track the devices acquired
by each instance. Preserve native receivers, options and descriptors, and
destroy a device only after its owner has finished native cleanup.

The generated API exposes the pinned `speech.h` C functions directly. Handles,
pointer out-parameters, pointer-sized counts, and 64-bit integers use bigint in
the public host API. Raw Wasm32 pointer/size_t exports and callbacks use Number,
while uint64_t/int64_t values remain bigint. `api` calls return
Promises and serialize native access. The generated schema and compiled
fingerprint must match. ABI 3 describes the wire convention; upstream speech API
compatibility is separately reported by `speech_api_version_major/minor()`.

Load with `speech_load_params_new`, explicit load setters, and
`speech_model_load`. This single-threaded Wasm build accepts a thread count of
one. Request options keep upstream validation and defaults. Use
`speech_model_info_*` to read the model task and supported options. Allocate
pointer out-parameters with `core.allocPointer()` and read them with
`core.readPointer(slot)`. Refresh views after awaited calls because Wasm memory
may have grown. Release each handle with its matching `speech_*_free` function;
use `core.free` only for caller allocations. Free requests and conversations
before their model.

Use `core.bytes(pointer, length)` for a writable view into the Wasm heap.
For borrowed data, check the pointer and use `core.copyBytes(pointer, length)`
while the data is valid. This accepts const pointers and returns a separate
array. Specify the length in bytes, including for arrays of float samples.

File-producing operations write to the current module's filesystem. Read the
finished bytes with `core.module.FS.readFile(path)` and remove the file with
`core.module.FS.unlink(path)` after copying or saving it. Use
`readFile(path, { encoding: 'utf8' })` for text. `writeFile` accepts text and
byte arrays. Use `FS.readdir` to list outputs and `FS.stat(path).size` to
check the byte count before reading. Use the read-only mount helper for large
input files.

The upstream `speech_quantize` converter starts a worker thread even for one
row. This single-threaded target cannot start that thread. Weight conversion
returns `SPEECH_ERROR_OUT_OF_MEMORY` with a thread creation error. Convert the
weights with a thread-enabled native build before loading them here.

Failures return a speech status. Read `speech_last_error` and
`speech_last_error_option` before another library call replaces them. The error
strings are borrowed. The host does not convert statuses into exceptions.

## Speech synthesis

Check `speech_model_info_takes` before offering model-specific options such as
`SPEECH_OPT_VOICE_CAPTION` or `SPEECH_OPT_CODEC_DECODER`. Pass a synchronous
`speech_audio_callback` to `speech_synthesize`. Each call borrows a block of
mono float samples at the model's sample rate. Copy the indicated sample count
before returning. Return zero to continue or nonzero to stop. Keep the callback
registered until the synthesis call settles.

## Streaming transcription

Speech API 4.8 and later support incremental input for recognition models that take
`SPEECH_OPT_CHUNK_SIZE_MS`. Use `speech_transcribe` for other recognition models.
Call `speech_transcription_start` with a request containing options only and
the input sample rate. Send mono PCM with `speech_transcription_push`. Copy the
settled UTF-8 prefix from `speech_transcription_text` before the next push,
end or free. After `speech_transcription_end` succeeds, the final result from
`speech_transcription_result` is borrowed until `speech_transcription_free`.
Free the transcription before its model, including after a failed push or end.

For models that take `SPEECH_OPT_BEAM_SIZE` (API 4.10), pass an integer with
`speech_request_set_int` when using beam search. For example, chibi-asr-v2
defaults to a beam width of 8 and also accepts 4. When setting
`SPEECH_OPT_DECODING` to `"greedy"`, leave the beam size unset.

## Turn-taking prediction

For a `SPEECH_TASK_TURN_TAKING` model, call `speech_turn_start` with an empty
request and a synchronous `speech_turn_callback`. The request can then be freed.
Pass synchronized 16 kHz float PCM for two speakers to `speech_turn_push`, with
the sample count per channel. Supply explicit silence for a quiet channel.
Each complete 80 ms frame produces a prediction. `speech_turn_end` discards
the incomplete tail.

The callback borrows a `const speech_turn_frame *` until it returns. Read
`time_sec` with `core.getField`. Use `core.fieldAddress` for arrays such as
`p_bins`, which holds two rows of four floats in speaker order. Copy needed
values before returning. Return zero to continue or nonzero to stop, and
avoid calling the model inside the callback. Free the stream with
`speech_turn_free` before removing the callback or freeing the model, including
after an error or cancellation.

## Full-duplex dialogue

For a dialogue model, create a request, set its character/voice/sampling options,
and call `speech_dialogue_start`. Give microphone PCM to
`speech_dialogue_push` as it arrives. Start emits the first output frame before
returning; each complete input frame produces the next output frame. Obtain the
model's sample rate and frame length through `speech_model_info_sample_rate` and
`speech_model_info_frame_samples`. Upstream resamples input PCM from the rate
passed to start. `speech_dialogue_end` drops input shorter than a complete frame.

Register a synchronous frame callback with `module.addFunction(callback, 'ipppp')`
and pass its table pointer to `speech_dialogue_start`. The callback receives
`samples`, `n_samples`, UTF-8 `text`, and caller data. Copy needed audio/text
before returning; both are borrowed for that callback only. Return zero to
continue or nonzero to stop. Use the native pointer signature `p` for pointers
and `size_t`; Wasm32 callbacks receive native Number values. Normalize borrowed
pointers with `fromNativePointer` before using them as public handles. Callback table entries must stay
registered until their conversation is freed. Callbacks must catch their own
errors and must not invoke the library again with the same model.

Audio callbacks for synthesis and enhancement use signature `ippp`.

## Cancellation

Native `speech_request_cancel` is a synchronous leaf for request cancellation. The
generated `core.api.speech_request_cancel` still uses the host's asynchronous
serialization guard and rejects while another native call is pending. To cancel
a suspended request, create a separate ABI caller while idle, then use its
declared synchronous leaf:

```js
import { createAbiCaller } from 'browser-inference-core/speech-cpp/host';

const cancellation = createAbiCaller({
  module: core.module,
  schema: core.schema,
  suspension: 'jspi',
  gate: undefined,
});
// request is the still-live speech_request handle for the pending operation.
cancellation.callSync({ name: 'speech_request_cancel', args: [request] });
```

The raw export `core.module._speech_request_cancel` is also synchronous, but
requires a native Wasm32 Number pointer. Use
`toNativePointer({ value: request, pointerBytes: core.pointerBytes })` to convert
a public bigint handle with range checking. Only explicitly declared synchronous leaves may bypass the guard;
keep the request alive until the pending call settles. Dialogue
stops via the frame callback or by ending/freeing it between calls. A Worker
running native code cannot receive application messages until it yields; the
caller owns scheduling, audio playback/capture, queues, and interruption policy.

## Model files

`mountReadOnlyFile(core, path, { size, read(destination, offset) }, { maxChunkBytes })`
mounts a synchronous random-access source in Emscripten's FS. Reads are bounded,
short reads are retried, async reads and mmap are rejected. This does not copy the
whole model into Wasm memory. The upstream loader reads metadata and uploads
weights in bounded pieces, using 64-bit file offsets. FileReaderSync with
Blob.slice or an OPFS sync handle can implement the caller-owned source.

Keep the source consistent and mounted until all native users are freed. The
core does not own downloads, persistence, locks, model selection, a Worker, or
device/memory budgets. The 4 GiB linear-memory ceiling does not enlarge WebGPU
device limits, and API
availability does not establish that a model fits or meets real-time latency.
Device memory queries retain the pinned backend's meaning; its WebGPU result
currently describes a buffer-size limit, not measured free or total GPU memory.
