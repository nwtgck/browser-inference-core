# Native chat and multimodal bindings

This repository separates the heavy Wasm build and artifact publication from
application builds. It exposes upstream operations; applications own history, media input,
workers, generation, sampling, stopping, approval, tool execution, and cancellation.
Jinja and model-specific output parsing stay in upstream llama.cpp.

## Generated module

The Emscripten module works independently of the always-shipped `host/`.
Applications can use that tested example to implement their own TypeScript host code:

```js
import createNative from './profiles/cpu-wasm32/browser/core.mjs';
const native = await createNative();
const inputs = new native.common_chat_templates_inputs();
const messagesJSON = native.common_json.parse('[{"role":"user","content":"Hello"}]');
const messages = native.common_chat_msgs_parse_oaicompat(messagesJSON);
inputs.messages = messages;
// Create native.common_chat_templates(modelPointer, templateOverride, bos, eos),
// then call templates.apply(inputs). Release every owned Embind object.
messages.delete();
messagesJSON.delete();
inputs.delete();
```

Emscripten's `--emit-tsd` writes each profile's `core.d.ts` alongside `core.mjs`;
the package's profile import resolves those generated types. Embind registers the upstream message, tool, input, result, diff, delimiter,
parser-parameter, and PEG-arena types, plus their vectors, maps, and enums.
`common_json.parse()` / `dump(-1)` and the upstream OpenAI-compatible helpers
handle JSON. There is no lcore JSON field mapper or alternate message schema.
Constructors retain upstream defaults, including empty message/tool vectors.

`inputs.tool_choice` now holds a `common_chat_tool_choice` with a `mode` and an
`allowed` string vector. The enum moved to `common_chat_tool_choice_mode`.
For a mode alone, construct a choice and assign it to the inputs.

```js
const mode = native.common_chat_tool_choice_mode.COMMON_CHAT_TOOL_CHOICE_REQUIRED;
const choice = new native.common_chat_tool_choice(mode);
inputs.tool_choice = choice;
choice.delete(); // inputs owns a copy
```

`common_chat_tool_choice_parse_oaicompat(choiceJSON, tools)` takes a
`common_json` and the supplied `common_chat_tools` vector. It returns an owned
choice. Use `native.common_json.parse('"auto"')` for a JSON string choice, or
pass a named `function` or `allowed_tools` object as JSON. Upstream checks that
each name matches exactly one supplied tool. A named function requires that
tool. An empty `allowed_tools` list with mode `auto` disables calls. In a
directly constructed choice, an empty `allowed` vector leaves all names
available unless the mode is `NONE`. Check `choice.allows(name)` for the
effective restriction. Release the JSON, vector and choice handles, including
copies read from `inputs.tool_choice` and `choice.allowed`.

For streaming tool calls, keep a `string_vector` of IDs for one assistant turn.
Call `message.set_tool_call_ids(ids, generateId)` on each snapshot before
computing diffs. Upstream reuses the cache, keeps existing IDs on new calls
and invokes `generateId()` only for missing ones. Delete the vector at the
end of the turn.

`inputs.prompt_hints` defaults to `true`. With tools supplied, Jinja can append
`choice.prompt_hint()` to the last user message when rendering a generation
prompt. Set `prompt_hints` to `false` to omit that reminder while retaining
the restriction. To apply it manually, `choice.apply_prompt_hint(messagesJSON)`
updates the supplied JSON array in place. `common_chat_tool_parameters(functionJSON)`
returns an owned schema for a tool's inner `function` object, treating absent,
null or empty parameters as a zero-argument schema.

`chat_template_kwargs` is the upstream string map: its values are serialized JSON.
Clock duration/time-point types expose `now` without a custom timestamp format;
`system_clock_period_num()` / `system_clock_period_den()` return exact integer
duration ratios. Upstream Jinja currently
recomputes its clock and overrides `add_bos`/`add_eos`.

`common_chat_templates` is a small owner for upstream's opaque, custom-deleter
resource. Its methods directly call upstream apply/source/capability/formatting
operations. `delete()` invokes upstream cleanup. Supply every bound argument;
C++ default arguments do not become JavaScript defaults. Its model argument is a checked
`bigint` pointer from the C API; string overrides are ordinary JS strings.

`templates.get_asr_prompt(language, audioLengthSeconds, context)` accepts
zero to three arguments. Omitted trailing arguments use upstream defaults.
The one-argument form replaces `get_asr_prompt_with_language(language)`.
Supply the duration in seconds and extra information such as names.
Use `0` for unknown duration and an empty string for each optional string.
When `needs_audio_length` is true, obtain the actual duration and call again
before rendering. Put media before the user text when `media_first` is true.
Use the preset's `user` text when `has_context` is true and avoid appending
the language twice when `has_language` is true. Release each preset with
`delete()`.

For Qwen3-ASR, a recognized language supplies the `assistant_prefix` at the start of
the assistant turn. To continue it, use the prefix as the final assistant
message, set `continue_final_message` to `COMMON_CHAT_CONTINUATION_AUTO` and
`add_generation_prompt` to `false`. Use `COMMON_REASONING_FORMAT_AUTO` to
keep the language separate from the transcript. An empty prefix needs no
assistant prefill.

`templates.get_speech_system_prompt(language, voice)` returns the system
instruction for speech output on templates such as LFM3-Audio. It returns
an empty string when the instruction is unused. For a model's separate
text-to-speech template, use `templates.get_tts_prompt(text, language, voice)`.
Pass a fourth argument `g2p` to provide pronunciations to the template's
`tts_g2p(word)` function. Returning an empty string gives Jinja `none`.

Both `generateId` and `g2p` must return a string synchronously. They are
used only for that call. Do not throw, reenter the same operation or dispose
its handles from the callback. If the callback fails, discard partial
results, including the ID cache.

At the v0.8.0 pin, `templates.get_caps()` returns an owned `common_json`,
including boolean capabilities and the `reasoning_effort_levels` string array.
Use `JSON.parse(caps.dump(-1))` to inspect it and then call `caps.delete()`.
This replaces the upstream method's previous boolean-map return type.

For the raw grid dimensions of an image chunk, pass its borrowed image tokens
to `mtmd_image_tokens_get_nx` and `mtmd_image_tokens_get_ny`. Both return
`bigint`. Keep the containing chunk alive during the queries. For placing
tokens in a decoder sequence use `mtmd_image_tokens_get_decoder_pos`.
Positions can advance linearly or account for special tokens, so the
coordinates alone cannot recover every grid.

The generated `mtmd_get_video_config` binding uses caller-owned return storage:
allocate it with `core.allocRecord('mtmd_video_config')`, pass that pointer as
the first argument, inspect fields through the generated layout queries, and
release it with `core.free(pointer)`. The new `no_soundtrack` field in
`mtmd_helper_video_init_params` changes its size; never reuse an older artifact's
hardcoded layout. These APIs do not enable subprocess video helpers in Wasm.

Embind owns returned value objects and STL containers; call `delete()` on them.
Class-valued properties and vector elements use standard copy behavior: modifying
a retrieved copy does not update its parent until assigned back. String conversion
uses Embind's standard allocation handling. Enum values are standard Embind enum
objects, not lcore integers or booleans. Size-based values follow the selected ABI;
compare absent diff indices with `common_chat_no_tool_call_index()`, which returns
the native `size_t` sentinel in the selected ABI's integer representation.

### Native prompt, input and parser values

`common_chat_params.prompt` is an owned `common_chat_prompt`. Its `parts`
vector holds `common_chat_prompt_part` values with `text` and a numeric `mark`.
`append(text, mark)` now takes the upstream flags. Replace `false` with `0`
for template text and `true` with `native.COMMON_CHAT_MARK_INPUT` for user text.
For media, combine `native.COMMON_CHAT_MARK_INPUT | native.COMMON_CHAT_MARK_MEDIA`.
The `is_input` and `is_media` properties are read-only. Set `part.mark` to
change the flags and keep the full mark when copying parts.
`str()` flattens parts for display. When tokenizing, disable special-token
parsing for any part with `is_input` set, including media.
`replace_last(from, to)` skips user-input parts, including marked media.

Choose a nonempty `media_marker` string for each request that cannot appear
in user text. Use it in the message's media parts and assign it to
`sessionParams.media_marker`. The session stores a copy for the caller to read
with `session.media_marker()`. Some Jinja transformations preserve marker text
while losing the media flag. Check the marker text when splitting the prompt
and verify the media count before tokenization. Both template renderers
ignore empty strings when identifying media delimiters.

`common_chat_params.parser` is now a native `common_peg_arena` value. Retain the
owned arena and use `common_chat_peg_parse(arena, input, isPartial, parserParams)`.
Alternatively assign it once to `parserParams.parser` and reuse
`common_chat_parse(input, isPartial, parserParams)`. Upstream's parser-parameter
constructor copies format and generation prefix, **not** the parser itself.
There is no serialization round trip: `load`, `save`, arena JSON methods and the
old delimiter JSON parse/dump helpers were removed upstream and are no longer
bound. Persist messages/template inputs and re-apply them instead of persisting
an old serialized parser. Delimiter fields/vectors remain directly available.

For the `common_chat_msg_spans` returned by `message_delimiters.split(tokens, skips)`,
`last_user_message_pos()` gives the starting token index of the last user
message and `last_user_message_end()` gives its exclusive end. Both return
signed 32-bit indices as JS numbers on either pointer width, or `-1` when
there is no user message.

Parsing now takes `common_chat_input`, not a raw string. Construct it from a string
for text without token identity; append generated pieces with `append(piece, token)`.
`tokens` contains one entry per UTF-8 **byte**: a token ID on the piece's first byte
and the null-token sentinel on continuation bytes. `append_input`, `prepend_input`,
`prepend`, `truncate` and `substr` preserve the upstream byte-indexed representation.
Avoid assigning `text` and `tokens` independently unless their invariant is maintained.
`common_chat_input_tokenize(vocabPointer, text)` requires a valid vocabulary pointer.
This function parses special tokens as upstream specifies; it is not a replacement
for segment-aware prompt tokenization. Index/size arguments follow native `size_t`
width (number on Wasm32, bigint on Wasm64), not the fixed-width C pointer wrapper ABI.

When the token pieces reconstruct different text, `common_chat_input_tokenize`
keeps the original text and fills its token positions with the null sentinel.
Prefixes that round-trip keep their token IDs. Single-threaded Wasm modules
disable the `llama-common` logger at initialization because even a warning on
this fallback would start a worker thread. This also suppresses error messages,
so details reported only through this logger are unavailable. The separate
llama.cpp log callback and exceptions from chat operations remain available.

`common_chat_session` exposes the upstream incremental parser/continuation state.
Its full constructor takes `(templates, vocabPointer, inputs, sessionParams)`;
`0n` is accepted for the optional vocabulary to retain upstream's text-only path.
A default session handles plain content. `feed(input)` returns an owned message
snapshot; `finish(input)` performs the final parse and is called exactly once.
Pass an empty input object when no final chunk remains. Do not feed or finish a
finished session. `common_chat_session_params` holds `echo`, `debug` and
`media_marker`. Set reasoning, tool and continuation choices on template inputs.

The session constructor does not borrow JavaScript template/input handles. Session
accessors and `feed`/`finish` return copies, so returned handles survive later
updates and session deletion; every handle still needs `delete()`. The session is
a parsing owner, not a generation loop or sampler manager. Upstream's
`apply_sampling(common_params_sampling&)` is not bound here because that sampling
object is not part of this surface. Retain the apply-result grammar/lazy triggers,
stops, preserved tokens and reasoning metadata for the caller's existing sampler
setup; constructing a session does not install them into a sampler.

JSON-schema grammar conversion and reasoning-budget sampler primitives are also
bound. Sampler pointers use the C API's destructor or transfer to a sampler chain.
`common_reasoning_budget_get_end_match_copy()` returns an owned token-vector copy,
empty when no end marker has matched. Call `.delete()` on this copy after use. It
remains valid after sampler mutation or release; changing it does not alter the
sampler. The old borrowed-reference getter is not exported. No reasoning policy or
generation loop is added by these bindings.

Native chat calls are synchronous and may throw. Raw C calls retain their own
signatures and profile-specific suspension behavior. For Asyncify, use
`ccall(..., { async: true })` to wait for completion; awaiting a raw export does
not wait for a suspended operation. The example loader configures this automatically.
Applications must sequence all access to one instance,
including Embind calls during pending GPU operations. The optional reference
`core.api` Promise wrapper and its busy guard apply only to calls through that wrapper.

## Explicit overload contracts

Every named C++ function pointer directly registered in `native/chat/chat-embind.cpp`
uses Embind's standard `select_overload`, including currently non-overloaded free
functions, static methods, and instance methods. The signature is a handwritten
contract for the existing JavaScript surface, not a type deduced from whichever
upstream function happens to be available. For example:

```cpp
function("common_chat_verify_template",
    select_overload<bool(const std::string &, bool)>(&common_chat_verify_template));
// Constness and the owning class are explicit for member functions.
class_<common_json>("common_json")
    .function("dump", select_overload<std::string(int) const, common_json>(&common_json::dump));
```

The owning class is intentional. Specifying only `select_overload<Signature>` for
an instance method still asks the compiler to deduce `ClassType`. A future
same-name member function template can make that deduction ambiguous even when
the desired method remains. `select_overload<Signature, ClassType>` removes that
last inference. Static functions use the ordinary free-function-pointer form.
`select_const` alone does not specify argument/return types and is not a substitute.

No custom dispatcher, overload registry, name-based fallback, or generated
adapter is introduced. The implementation retains names, argument order, native
widths, const/reference qualifiers, return values and Embind ownership behavior.
For standard clock functions, the declared duration/representation aliases remain
platform-native; no assumption about their integer width or clock resolution is
added. Using a non-noexcept pointer signature also accepts the standard library's
noexcept methods without adding an exception-policy change at the JS boundary.

This prevents ambiguity when **the selected overload still exists** and other
overloads are added. A removed or changed selected signature is intentionally a
compile error; the bridge must not silently bind a different interface. Identical
types with changed behavior still need runtime tests. Field properties, enum
values and explicitly typed constructors are not unqualified function-pointer
registrations. Existing captureless pointer/ownership adapters retain their
ordinary typed call expressions; this policy does not attempt to freeze overload
resolution inside every adapter, upstream implementation, or generated C wrapper.
There is no change to the upstream source overlay or its application checks.

The ordinary runtime build compiles `native/chat/chat-embind.cpp` against the
selected upstream and Emscripten headers and emits its real module declarations.
That checks the complete registrations, selected signatures and adapter bodies.
A declaration or native type fixture alone does not establish Embind marshalling.

`tests/runtimes/llama_cpp/chat-surface.mjs` exercises the actual generated module:
JSON grammar conversion with both boolean values, static JSON factories, const
predicates, tool restrictions, audio presets, native parser reuse, marked prompts,
byte-indexed inputs and session value copies. The synthetic model's vocabulary exercises
both matching and changed generation prefixes. The saved-package validation
runner includes these checks in the runtime smoke test.
`tests/runtimes/llama_cpp/chat-native`
links the native chat library and uses the same pinned Qwen3 template without
model weights or network access. Native parser behavior and Wasm marshalling are
separate evidence; see [verification](../../../docs/verification.md).

Reference: [Embind select_overload](https://emscripten.org/docs/api_reference/bind.h.html#select-overload-and-select-const).

## Multimodal C API and validation

The generator includes non-deprecated `mtmd.h` / `mtmd-helper.h` C declarations,
records, and constants for mmproj loading, capability queries, RGB/PCM and encoded
file input, chunks, batching, encoding, decoder positions, and audio generation.
Large media buffers remain in linear memory through C APIs. Follow the pinned
headers for borrowed buffer sizes/lifetimes; chunk save/load preserves placeholder
metadata, not encodable media data. OpenAI message helpers accept text/media markers,
not image URLs or audio payloads; upstream serialization may concatenate media parts.

An `mtmd_batch` borrows its media chunks. Keep them alive until you clear the
batch with `mtmd_batch_clear` for reuse or release it with `mtmd_batch_free`.
After `mtmd_batch_encode` succeeds, `mtmd_batch_transfer_output` appends a range
of encoded rows and their positions to a `llama_batch_ext`. Pass the start
position of the whole chunk even for a nonzero row offset. The result is the
first destination index or a negative error. For host access,
`mtmd_batch_get_output_embd` returns a borrowed pointer valid until the batch
is modified or freed.

To decode a whole encoded chunk, call `mtmd_helper_decode_batch_chunk` with
a positive batch size. Its optional synchronous
`mtmd_helper_post_decode_range_callback` receives the chunk-relative token
offset, token count and user data after each successful decode step. Return
zero to continue. A nonzero result stops decoding and is returned to the caller.

Subprocess video APIs are excluded (`MTMD_VIDEO=OFF`); applications can supply RGB frames.
Profiles remain single-threaded. The build-tree [audio threading overlay](audio-single-thread.md)
serializes shared mel and Parakeet preprocessing in non-pthread Emscripten builds.
Qwen3-TTS speaker preprocessing otherwise requests four threads independently of
`n_threads=1`. This fix requires rebuilt runtime artifacts; it is not a new API.
Audio generation is experimental upstream. Exposed APIs do not certify model support.

Actions checks all five profiles in browser and test variants, standard type generation, package/schema consistency and size limits,
then exercises direct generated-module chat primitives and RGB/PCM allocation in
CPU Chromium. Trained tool-model inference, image/audio mmproj inference, and WebGPU
inference remain separate validations. Native host smoke covers C bindings only.


## WebGPU BF16 vision weights

WebGPU runtimes expand vision Brain Floating Point 16 (BF16) weights to F32 in
memory to avoid the pinned backend's BF16 matmul fallback. Model files and
language-model weights are unchanged. Converted resident weights use twice the
BF16 space; conversion scratch is bounded to 1.5 MiB. Existing WebGPU kernels may
still use F16 intermediate storage, so this is not full-F32 arithmetic. Native
`lcb_clip: bf16-f32` and `lcb_clip: matmul placement` summaries contain only counts
and byte totals, not paths or tensor values. Real-model speed and quality must be
validated separately; the workaround does not guarantee GPU placement for all
operations or sizes.

## Upstream audio generation boundary

The core exposes the pinned upstream audio helper without a downstream language
capability query or waveform-tail optimization. Manual language selection and the
upstream model default remain available through the existing input contract;
features in another reference implementation do not imply llama.cpp support.
The single-thread reference-audio preprocessing workaround is a separate retained
compatibility exception. See the [exception register](../upstream-patches/README.md).
