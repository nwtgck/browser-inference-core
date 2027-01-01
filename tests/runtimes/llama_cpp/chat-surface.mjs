/** Check both generation-prefix paths with the synthetic model's byte vocabulary. */
export function checkChatInputTokenization({ native, vocab }) {
  if (!vocab) {
    throw new Error('Missing synthetic vocabulary');
  }
  const tokenize = text => {
    const input = native.common_chat_input_tokenize(vocab, text);
    try {
      const tokens = input.tokens;
      try {
        if (input.text !== text || Number(tokens.size()) !== text.length) {
          throw new Error('Chat tokenization changed the ASCII generation prefix or its byte count');
        }
        return Array.from(tokens);
      } finally {
        tokens.delete();
      }
    } finally {
      input.delete();
    }
  };
  // The byte vocabulary encodes the SentencePiece space marker after <s>.
  // The upstream warning must allow the original text to survive without IDs.
  if (tokenize('<s>assistant').some(token => token !== -1)) {
    throw new Error('Chat prefix retained token IDs for different text');
  }
  const exact = tokenize('<s>');
  if (exact[0] !== 1 || exact[1] !== -1 || exact[2] !== -1) {
    throw new Error('Chat prefix lost the matching BOS token');
  }
}

/** The synthetic model embeds a separate text-to-speech template. */
export function checkChatPronunciation({ native, model }) {
  const templates = new native.common_chat_templates(model, '', '', '');
  try {
    const words = [];
    const rendered = templates.get_tts_prompt('東京', 'ja', 'test', word => {
      words.push(word);
      return 'とうきょう';
    });
    if (rendered !== 'ja|test|とうきょう' || words.length !== 1 || words[0] !== '東京') {
      throw new Error('The TTS template lost the word, pronunciation, language or voice');
    }
    if (templates.get_tts_prompt('東京', '', '') !== '||unknown' || templates.get_tts_prompt('東京', '', '', () => '') !== '||unknown') {
      throw new Error('A missing pronunciation must become Jinja none on each call');
    }
  } finally {
    templates.delete();
  }
}

/** Actual generated Embind module and public C facade; no example runtime. */
export async function checkChatSurface({ core, template }) {
  const native = core.module;
  const check = (value, label) => {
    if (!value) {
      throw new Error(label);
    }
  };
  const objects = [];
  const own = value => {
    objects.push(value);
    return value;
  };
  const json = value => own(native.common_json.parse(JSON.stringify(value)));
  const toJS = value => JSON.parse(value.dump(-1));
  const input = text => own(new native.common_chat_input(text));
  try {
    // Exercise static and const-member bindings as well as the JSON grammar
    // free function below. Explicit native signatures must preserve the API.
    const emptyJSON = own(new native.common_json());
    const emptyArray = own(native.common_json.array());
    const emptyObject = own(native.common_json.object());
    check(emptyJSON.is_null(), 'Default JSON null changed');
    check(emptyArray.is_array() && Number(emptyArray.size()) === 0, 'JSON array factory changed');
    check(emptyObject.is_object() && Number(emptyObject.size()) === 0, 'JSON object factory changed');
    const textMessage = own(new native.common_chat_msg());
    check(textMessage.empty() && !textMessage.contains_media(), 'Default message predicates changed');
    textMessage.content = 'typed member';
    check(!textMessage.empty() && textMessage.render_content('|') === 'typed member', 'Message member binding changed');
    textMessage.role = 'user';
    textMessage.extra_json = '{"routing":"kept"}';
    const extraMessages = own(new native.common_chat_messages());
    extraMessages.push_back(textMessage);
    check(JSON.parse(own(extraMessages.get(0)).extra_json).routing === 'kept', 'Extra message metadata lost on native copy');
    const parsedExtra = own(native.common_chat_msgs_parse_oaicompat(json([{ role: 'user', content: 'hello', routing: 'parsed' }])));
    check(JSON.parse(own(parsedExtra.get(0)).extra_json).routing === 'parsed', 'Extra message metadata missing from parser');
    const reference = own(new native.common_chat_msg_content_part());
    reference.type = 'tool_reference';
    reference.name = 'lookup';
    const referenceParts = own(new native.common_chat_content_parts());
    referenceParts.push_back(reference);
    const referenceMessage = own(new native.common_chat_msg());
    referenceMessage.role = 'user';
    referenceMessage.content_parts = referenceParts;
    check(toJS(own(referenceMessage.to_json_oaicompat(false))).content[0].name === 'lookup', 'Tool reference name lost');
    const deferred = own(new native.common_chat_tool());
    check(deferred.defer_loading === false, 'Deferred tool default changed');
    deferred.name = 'later';
    deferred.description = '';
    deferred.parameters = '{}';
    deferred.defer_loading = true;
    const deferredTools = own(new native.common_chat_tools());
    deferredTools.push_back(deferred);
    check(toJS(own(native.common_chat_tools_to_json_oaicompat(deferredTools)))[0].function.defer_loading === true, 'Deferred tool flag lost');
    // The parse error must return false without starting the llama-common log worker.
    check(native.common_chat_verify_template('{% if true %}', true) === false, 'Expected false for an unclosed Jinja block');
    const templates = own(new native.common_chat_templates(0n, template, '', ''));
    check(templates.was_explicit(), 'Template override lost');
    const asr = own(templates.get_asr_prompt());
    const localizedAsr = own(templates.get_asr_prompt('English'));
    check(typeof asr.has_language === 'boolean' && typeof localizedAsr.has_language === 'boolean', 'ASR language metadata missing');
    check(asr.assistant_prefix === '' && localizedAsr.assistant_prefix === '', 'Unexpected ASR prefix on a chat template');
    // Exercise the upstream audio presets with small Jinja templates and no model weights.
    const audioTemplate = prefix => own(new native.common_chat_templates(0n,
      prefix + '{% for message in messages %}{{ message.content }}{% endfor %}', '', ''));
    const vibeVoice = audioTemplate('This assistant transcribes audio input into text output in JSON format.');
    const initialAsr = own(vibeVoice.get_asr_prompt());
    check(initialAsr.needs_audio_length && initialAsr.media_first && !initialAsr.has_context, 'Audio-first ASR instructions missing');
    const durationAsr = own(vibeVoice.get_asr_prompt('', 12.5));
    check(durationAsr.user.includes('12.50') && !durationAsr.has_context, 'ASR duration or default context changed');
    const timedAsr = own(vibeVoice.get_asr_prompt('', 12.5, 'Tokyo'));
    check(timedAsr.user.includes('12.50') && timedAsr.has_context && timedAsr.user.includes('Tokyo'), 'ASR length or context was dropped');
    const qwenAsr = own(audioTemplate('<asr_text>').get_asr_prompt('ja', 0, 'Tokyo'));
    check(qwenAsr.system === 'Tokyo' && qwenAsr.assistant_prefix.includes('Japanese') && !qwenAsr.media_first, 'ASR language or system context missing');
    const speech = audioTemplate('<additional_tools></additional_tools>').get_speech_system_prompt('ja', 'female');
    check(speech.includes('Japanese') && speech.includes('female'), 'Speech language or voice missing');
    check(templates.get_speech_system_prompt('ja', 'female') === '', 'Ordinary template gained a speech instruction');
    check(templates.get_tts_prompt('hello', 'English', '') === '', 'An absent TTS template must stay empty');
    const caps = own(templates.get_caps());
    const capabilities = toJS(caps);
    check(caps.is_object() && typeof capabilities.supports_tool_calls === 'boolean', 'Template capabilities must retain the upstream JSON object');
    check(Array.isArray(capabilities.reasoning_effort_levels) && capabilities.reasoning_effort_levels.every(level => typeof level === 'string'), 'Reasoning effort levels missing');
    const tools = [{
      type: 'function',
      function: {
        name: 'lookup',
        description: 'Find weather',
        parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
      },
    }];
    const messages = [{ role: 'user', content: 'Weather in Tokyo?' }];
    const inputs = own(new native.common_chat_templates_inputs());
    check(Number(own(inputs.messages).size()) === 0, 'Native empty message default changed');
    const modes = native.common_chat_tool_choice_mode;
    const defaultChoice = own(inputs.tool_choice);
    check(defaultChoice.is_auto() && Number(own(defaultChoice.allowed).size()) === 0, 'Native tool choice default changed');
    const catalog = own(native.common_chat_tools_parse_oaicompat(json([...tools, {
      type: 'function',
      function: { name: 'archive', description: 'Archive weather', parameters: tools[0].function.parameters },
    }])));
    const parseChoice = choice => own(native.common_chat_tool_choice_parse_oaicompat(json(choice), catalog));
    for (const [name, mode] of [
      ['none', modes.COMMON_CHAT_TOOL_CHOICE_NONE],
      ['required', modes.COMMON_CHAT_TOOL_CHOICE_REQUIRED],
      ['auto', modes.COMMON_CHAT_TOOL_CHOICE_AUTO],
    ]) {
      check(parseChoice(name).mode === mode, `Unexpected tool choice mode for ${name}`);
      inputs.tool_choice = own(new native.common_chat_tool_choice(mode));
      check(own(inputs.tool_choice).mode === mode, `Tool choice did not round-trip for ${name}`);
    }
    const zeroArgs = toJS(own(native.common_chat_tool_parameters(json({ name: 'ping' }))));
    check(zeroArgs.type === 'object' && Object.keys(zeroArgs.properties).length === 0, 'Zero-argument tool schema missing');
    inputs.messages = own(native.common_chat_msgs_parse_oaicompat(json(messages)));
    inputs.enable_thinking = false;
    check(inputs.prompt_hints === true, 'Native prompt hint default changed');
    const lookup = { type: 'function', function: { name: 'lookup' } };
    const named = parseChoice(lookup);
    check(named.is_required() && named.allows('lookup') && !named.allows('archive'), 'Named function restriction lost');
    const subset = parseChoice({ type: 'allowed_tools', allowed_tools: { mode: 'auto', tools: [lookup] } });
    check(subset.is_auto() && Array.from(own(subset.allowed)).join(',') === 'lookup', 'Allowed tool list lost');
    const none = parseChoice({ type: 'allowed_tools', allowed_tools: { mode: 'auto', tools: [] } });
    check(none.is_none() && !none.allows('lookup') && defaultChoice.allows('lookup'), 'Empty allowed_tools must disable calls');
    const hintedMessages = json(messages);
    subset.apply_prompt_hint(hintedMessages);
    check(subset.prompt_hint().length > 0 && toJS(hintedMessages)[0].content.endsWith(subset.prompt_hint()), 'Tool hint did not update messages');
    inputs.tools = catalog;
    inputs.tool_choice = named;
    // Choice and vector properties are owned copies. Change one without changing the active selection.
    const alternate = own(inputs.tool_choice);
    const names = own(alternate.allowed);
    names.set(0, 'archive');
    alternate.allowed = names;
    check(alternate.allows('archive') && !own(inputs.tool_choice).allows('archive'), 'Mutating a tool choice changed its parent');
    const restricted = own(templates.apply(inputs));
    check(!restricted.grammar_lazy && restricted.grammar.length > 0 && own(restricted.prompt).str().includes(named.prompt_hint()), 'Required tool did not reach the renderer');
    const generated = '<tool_call>\n{"name":"lookup","arguments":{"city":"Tokyo"}}\n</tool_call>';
    const requiredParams = own(new native.common_chat_parser_params(restricted));
    const requiredResult = own(native.common_chat_peg_parse(own(restricted.parser), input(generated), false, requiredParams));
    check(own(own(requiredResult.tool_calls).get(0)).name === 'lookup', 'Required tool did not reach the parser');
    inputs.tool_choice = alternate;
    check(own(templates.apply(inputs)).grammar !== restricted.grammar, 'Changing only the allowed tool did not change the grammar');
    alternate.mode = modes.COMMON_CHAT_TOOL_CHOICE_NONE;
    check(alternate.is_none() && own(inputs.tool_choice).is_required(), 'Assigning a choice did not copy its mode');
    inputs.tools = own(native.common_chat_tools_parse_oaicompat(json(tools)));
    inputs.tool_choice = own(new native.common_chat_tool_choice(modes.COMMON_CHAT_TOOL_CHOICE_NONE));
    check(own(inputs.tool_choice).is_none() && !own(inputs.tool_choice).allows('lookup'), 'Disabled tools still allowed');
    const hinted = own(own(templates.apply(inputs)).prompt).str();
    inputs.prompt_hints = false;
    const plain = own(own(templates.apply(inputs)).prompt).str();
    inputs.prompt_hints = true;
    inputs.tool_choice = own(new native.common_chat_tool_choice());
    const params = own(templates.apply(inputs));
    const prompt = own(params.prompt);
    check(prompt.str().includes('lookup') && prompt.str().includes('Weather in Tokyo?'), 'Jinja tools/messages missing');
    check(hinted.includes('Weather in Tokyo?') && hinted.length > plain.length && plain === prompt.str(), 'Tool choice hint toggle failed');
    check(typeof params.format.value === 'number', 'Chat format must retain its native enum');
    check(typeof params.grammar === 'string' && typeof params.grammar_lazy === 'boolean', 'Grammar metadata missing');
    check(typeof params.generation_prompt === 'string' && typeof params.supports_thinking === 'boolean', 'Generation metadata missing');
    check(typeof params.thinking_start_tag === 'string', 'Reasoning metadata missing');
    for (const field of ['thinking_end_tags', 'grammar_triggers', 'preserved_tokens', 'additional_stops']) {
      check(Number(own(params[field]).size()) >= 0, `Missing native vector: ${field}`);
    }
    const delimiters = own(params.message_delimiters);
    check(Number(own(delimiters.delimiters).size()) >= 0, 'Message delimiters missing');
    const arena = own(params.parser);
    check(!arena.empty() && Number(arena.size()) > 0, 'Missing native tool parser');
    const parserParams = own(new native.common_chat_parser_params(params));
    const emptyArena = own(new native.common_peg_arena());
    check(emptyArena.empty() && Number(emptyArena.size()) === 0, 'Default arena predicates changed');
    const parsed = own(native.common_chat_peg_parse(arena, input(generated), false, parserParams));
    const parsedJSON = toJS(own(parsed.to_json_oaicompat(false)));
    check(parsedJSON.tool_calls?.[0]?.function.name === 'lookup', 'Tool name not parsed');
    check(JSON.parse(parsedJSON.tool_calls[0].function.arguments).city === 'Tokyo', 'Tool arguments not parsed');
    own(native.common_chat_peg_parse(arena, input(generated.slice(0, -5)), true, parserParams));
    // v0.7.0 removed serialization. Assignment copies the upstream arena into
    // the parser parameters; repeated calls reuse that member without JSON.
    parserParams.parser = arena;
    const fromParams = own(native.common_chat_parse(input(generated), false, parserParams));
    check(own(fromParams.to_json_oaicompat(false)).dump(-1) === own(parsed.to_json_oaicompat(false)).dump(-1), 'Native parser member changed result');
    const sessionParams = own(new native.common_chat_session_params());
    const session = own(new native.common_chat_session(templates, 0n, inputs, sessionParams));
    check(session.has_template() && own(session.prompt()).str() === prompt.str(), 'Session template prompt changed');
    const firstChunk = own(session.feed(input(generated.slice(0, 12))));
    const firstSnapshot = own(firstChunk.to_json_oaicompat(false)).dump(-1);
    const completed = own(session.finish(input(generated.slice(12))));
    check(own(completed.to_json_oaicompat(false)).dump(-1) === own(parsed.to_json_oaicompat(false)).dump(-1), 'Session tool parsing changed');
    check(own(firstChunk.to_json_oaicompat(false)).dump(-1) === firstSnapshot, 'Session result handle aliases mutable state');
    check(!own(session.parser()).empty(), 'Session parser missing');
    const ids = own(new native.string_vector());
    let generatedIds = 0;
    const generateId = () => `generated-${++generatedIds}`;
    const calls = own(new native.common_chat_tool_calls());
    const call = own(new native.common_chat_tool_call());
    call.id = 'provided';
    calls.push_back(call);
    call.id = '';
    calls.push_back(call);
    for (const snapshot of [own(new native.common_chat_msg()), own(new native.common_chat_msg())]) {
      snapshot.tool_calls = calls;
      snapshot.set_tool_call_ids(ids, generateId);
      const assigned = own(snapshot.tool_calls);
      check(own(assigned.get(0)).id === 'provided' && own(assigned.get(1)).id === 'generated-1', 'Tool IDs changed across snapshots');
    }
    check(generatedIds === 1 && Number(ids.size()) === 2, 'A cached or existing tool ID was regenerated');
    inputs.messages = own(native.common_chat_msgs_parse_oaicompat(json([...messages,
      { ...parsedJSON, tool_calls: parsedJSON.tool_calls.map(call => ({ ...call, id: 'caller-assigned' })) },
      { role: 'tool', content: 'Sunny', name: 'lookup', tool_call_id: 'caller-assigned' }])));
    check(own(own(templates.apply(inputs)).prompt).str().includes('<tool_response>\nSunny'), 'Tool result history missing');

    const plainParams = own(new native.common_chat_parser_params());
    const previous = own(native.common_chat_parse(input('hel'), true, plainParams));
    const current = own(native.common_chat_parse(input('hello'), false, plainParams));
    const diffs = own(native.common_chat_msg_diff.compute_diffs(previous, current));
    const diff = own(diffs.get(0));
    check(diff.content_delta === 'lo', 'Streaming text diff failed');
    check(diff.tool_call_index === native.common_chat_no_tool_call_index(), 'Native missing-index sentinel changed');
    // Inputs keep token positions per UTF-8 byte, not per JS UTF-16 code unit.
    const tokenInput = input('a');
    tokenInput.append('あ', 17);
    check(tokenInput.text === 'aあ' && Number(tokenInput.size()) === 4, 'Token input byte length changed');
    check(Array.from(own(tokenInput.tokens)).join(',') === '-1,17,-1,-1', 'Token byte alignment changed');
    const nativeSize = typeof tokenInput.size() === 'bigint' ? BigInt : Number;
    const suffix = own(tokenInput.substr(nativeSize(1), nativeSize(3)));
    check(suffix.text === 'あ' && own(suffix.tokens).get(0) === 17, 'Token input slice lost token identity');
    const segmented = own(new native.common_chat_prompt('<start>'));
    segmented.append('<start>', native.COMMON_CHAT_MARK_INPUT);
    segmented.replace_last('<start>', '<changed>');
    check(segmented.str() === '<changed><start>', 'Replacement changed a user input segment');
    const segments = own(segmented.parts);
    check(Number(segments.size()) === 2 && own(segments.get(1)).is_input, 'Prompt segments flattened');
    const part = own(new native.common_chat_prompt_part());
    part.mark = native.COMMON_CHAT_MARK_INPUT;
    check(part.is_input && !part.is_media, 'Input flag did not mark a prompt part as user text');
    part.mark |= native.COMMON_CHAT_MARK_MEDIA;
    segmented.append('<image>', part.mark);
    const marked = own(own(segmented.parts).get(2));
    check(marked.is_media && marked.is_input && marked.mark === part.mark, 'Appending a media mark lost its flags');
    part.mark = 0;
    check(!part.is_input && !part.is_media, 'Clearing the mark did not restore template text');
    const mediaInputs = own(new native.common_chat_templates_inputs());
    const marker = '<image42>';
    mediaInputs.messages = own(native.common_chat_msgs_parse_oaicompat(json([{
      role: 'user',
      content: [
        { type: 'text', text: 'caption' }, { type: 'media_marker', text: marker },
      ],
    }])));
    sessionParams.media_marker = marker;
    const chatml = own(new native.common_chat_templates(0n, 'chatml', '', ''));
    const mediaSession = own(new native.common_chat_session(chatml, 0n, mediaInputs, sessionParams));
    sessionParams.media_marker = '';
    check(mediaSession.media_marker() === marker && session.media_marker() === '', 'Session media marker was shared or lost');
    const mediaParts = Array.from(own(own(mediaSession.prompt()).parts), own).filter(segment => segment.is_media);
    check(mediaParts.length === 1 && mediaParts[0].text === marker && mediaParts[0].is_input, 'Rendered media segment missing');
    const standalone = new native.common_chat_session();
    let snapshot;
    try {
      snapshot = own(standalone.feed(input('hel')));
      check(own(standalone.finish(input('lo'))).content === 'hello', 'Plain session stream failed');
    } finally {
      standalone.delete();
    }
    check(snapshot.content === 'hel', 'Session deletion invalidated an owned result');
    // Keep the public JSON + force_gbnf signature even when upstream adds
    // schema-document overloads. Both calls use the same owned common_json.
    const schema = json({ type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] });
    const schemaBefore = schema.dump(-1);
    for (const forceGbnf of [false, true]) {
      const grammar = native.json_schema_to_grammar(schema, forceGbnf);
      // This runtime disables LLGuidance, so both modes produce GBNF.
      check(typeof grammar === 'string' && grammar.includes('root ::='), `JSON schema grammar missing (force_gbnf=${forceGbnf})`);
      check(schema.dump(-1) === schemaBefore, 'JSON schema conversion changed the input');
    }
    const invalid = own(native.common_json.parse_no_throw('{'));
    check(invalid.is_discarded(), 'Upstream nonthrowing JSON parse changed');

    const trigger = own(new native.common_grammar_trigger());
    trigger.type = native.common_grammar_trigger_type.COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL;
    check(trigger.type === native.common_grammar_trigger_type.COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL, 'Grammar trigger enum changed');
    const delimiter = own(new native.common_chat_msg_delimiter());
    delimiter.role = native.common_chat_role.COMMON_CHAT_ROLE_TOOL;
    check(delimiter.role === native.common_chat_role.COMMON_CHAT_ROLE_TOOL, 'Delimiter role enum changed');
    const spans = own(new native.common_chat_msg_spans());
    check(spans.last_user_message_end() === -1, 'Empty spans have a user message end');
    spans.add(native.common_chat_role.COMMON_CHAT_ROLE_USER, nativeSize(0), nativeSize(2));
    spans.add(native.common_chat_role.COMMON_CHAT_ROLE_ASSISTANT, nativeSize(2), nativeSize(3));
    spans.add(native.common_chat_role.COMMON_CHAT_ROLE_USER, nativeSize(5), nativeSize(4));
    spans.add(native.common_chat_role.COMMON_CHAT_ROLE_ASSISTANT, nativeSize(9), nativeSize(3));
    check(spans.last_user_message_pos() === 5 && spans.last_user_message_end() === 9, 'Last user message range changed');
    const zero = own(new native.system_clock_duration(0n));
    inputs.now = own(new native.system_clock_time_point(zero));
    check(own(own(inputs.now).time_since_epoch()).count() === 0n, 'Native clock value changed');
    check(native.system_clock_period_num() > 0n && native.system_clock_period_den() > 0n, 'Native clock period missing');

    const starts = own(new native.llama_token_sequences());
    const ends = own(new native.llama_token_sequences());
    const start = own(new native.llama_tokens());
    start.push_back(1);
    const end = own(new native.llama_tokens());
    end.push_back(2);
    starts.push_back(start);
    ends.push_back(end);
    const budget = native.common_reasoning_budget_init(0n, starts, ends, end, 4,
      native.common_reasoning_budget_state.REASONING_BUDGET_IDLE);
    let endCopy;
    try {
      check(Number(own(native.common_reasoning_budget_get_end_match_copy(budget)).size()) === 0, 'Unexpected reasoning end match');
      await core.api.llama_sampler_accept(budget, 1);
      check(native.common_reasoning_budget_get_state(budget) === native.common_reasoning_budget_state.REASONING_BUDGET_COUNTING, 'Reasoning counting transition failed');
      await core.api.llama_sampler_accept(budget, 2);
      check(native.common_reasoning_budget_get_state(budget) === native.common_reasoning_budget_state.REASONING_BUDGET_DONE, 'Reasoning completion transition failed');
      endCopy = own(native.common_reasoning_budget_get_end_match_copy(budget));
      check(Number(endCopy.size()) === 1 && endCopy.get(0) === 2, 'Reasoning end copy is unreadable');
      check(Array.from(endCopy).join(',') === '2', 'Reasoning end copy is not iterable');
      const disposable = native.common_reasoning_budget_get_end_match_copy(budget);
      disposable.delete();
      check(native.common_reasoning_budget_get_state(budget) === native.common_reasoning_budget_state.REASONING_BUDGET_DONE, 'Deleting the owned copy changed sampler state');
      endCopy.set(0, 3);
      check(own(native.common_reasoning_budget_get_end_match_copy(budget)).get(0) === 2, 'Reasoning end copy aliases sampler state');
      await core.api.llama_sampler_reset(budget);
      check(Number(own(native.common_reasoning_budget_get_end_match_copy(budget)).size()) === 0, 'Reasoning reset retained the end match');
      check(endCopy.get(0) === 3, 'Reasoning reset invalidated the owned copy');
      await core.api.llama_sampler_accept(budget, 1);
      check(native.common_reasoning_budget_force(budget), 'Reasoning force failed');
      check(native.common_reasoning_budget_get_state(budget) === native.common_reasoning_budget_state.REASONING_BUDGET_FORCING, 'Reasoning force transition failed');
    } finally {
      await core.api.llama_sampler_free(budget);
    }
    check(endCopy.get(0) === 3, 'Sampler release invalidated the owned copy');

    // Bulk data stays in linear memory through the generated C ABI.
    const rgb = core.alloc(3);
    check(rgb !== 0n, 'RGB allocation failed');
    let bitmap = 0n;
    try {
      core.bytes(rgb, 3).set([13, 29, 47]);
      bitmap = await core.api.mtmd_bitmap_init(1, 1, rgb);
      check(bitmap !== 0n && (await core.api.mtmd_bitmap_get_n_bytes(bitmap)) === 3n, 'RGB bitmap failed');
      check(core.bytes(await core.api.mtmd_bitmap_get_data(bitmap), 3)[2] === 47, 'RGB pixels changed');
    } finally {
      if (bitmap) {
        await core.api.mtmd_bitmap_free(bitmap);
      }
      core.free(rgb);
    }
    const pcm = core.alloc(8);
    check(pcm !== 0n, 'PCM allocation failed');
    let audio = 0n;
    try {
      const bytes = core.bytes(pcm, 8);
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      view.setFloat32(0, 0.25, true);
      view.setFloat32(4, -0.5, true);
      audio = await core.api.mtmd_bitmap_init_from_audio(2n, pcm);
      check(audio !== 0n && (await core.api.mtmd_bitmap_is_audio(audio)) === 1, 'PCM bitmap failed');
    } finally {
      if (audio) {
        await core.api.mtmd_bitmap_free(audio);
      }
      core.free(pcm);
    }
    const chunks = await core.api.mtmd_test_create_input_chunks();
    check(chunks !== 0n, 'Missing upstream input chunks');
    try {
      const image = await core.api.mtmd_input_chunks_get(chunks, 1n);
      check(image !== 0n, 'Missing upstream image chunk');
      const tokens = await core.api.mtmd_input_chunk_get_tokens_image(image);
      check(tokens !== 0n, 'Missing upstream image tokens');
      check(await core.api.mtmd_image_tokens_get_nx(tokens) === 4n && await core.api.mtmd_image_tokens_get_ny(tokens) === 4n,
        'Image token grid dimensions changed');
    } finally {
      await core.api.mtmd_input_chunks_free(chunks);
    }
    check((await core.api.mtmd_helper_support_video(0n)) === 0, 'Unexpected subprocess video support');
    return {
      directGeneratedModule: true,
      nativeChatToolsAndHistory: true,
      reusedParser: true,
      nativeEnumsAndDefaults: true,
      reasoningSampler: true,
      multimodalBitmaps: true,
      trainedModelTools: false,
      multimodalModelInference: false,
    };
  } finally {
    for (const object of objects.reverse()) {
      object.delete();
    }
  }
}
