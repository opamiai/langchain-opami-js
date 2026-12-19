# langchain-opami

Hide private data before a prompt reaches the model, and put the real details back in the answer. Opami Protect middleware for LangChain.js agents.

It is the JavaScript twin of the Python package `langchain-opami`.

## Placeholders are pseudonymisation, not anonymity

The model sees placeholders such as `[PERSON_1]` instead of names, emails and
other private details. Anything Opami Protect misses stays in the text, and the
rest of the text can still point to a person. Treat the restored answer like the
original text.

## Install

Needs Node 22+ and LangChain.js 1.x.

```bash
npm install langchain-opami langchain @langchain/core
export OPAMI_API_KEY=...
```

Register and get 1 million characters free (a €1.00 credit). No card. See [pricing](https://console.opami.ai/docs/pricing).

## Use

```js
import { createAgent } from "langchain";
import { opamiProtectMiddleware } from "langchain-opami";

const agent = createAgent({
  model: "openai:gpt-6-luna", // any chat model
  tools: [],
  middleware: [opamiProtectMiddleware()], // reads OPAMI_API_KEY
});

const result = await agent.invoke({ messages: [{ role: "user", content: ticket }] });
console.log(result.messages.at(-1).content); // real details are back
```

Put `opamiProtectMiddleware()` **last** in the `middleware` array. The first
middleware wraps the model call outermost, so the last one sits closest to the
model: anything another middleware adds to the request is then protected too.

`opamiProtectMiddleware({ client, applyToInput = true, applyToToolResults = true,
allowUnprotectedBlocks = false, ...protectOptions })`. Pass your own
`OpamiProtect` client from `opami-protect` as `client`. Other options, such as
`exclude: ["email"]` or `model`, go to `client.protect(text, options)` on every
call. `output`, `seed`, `locale` and `idempotencyKey` are refused: `protect()`
always uses placeholders (the only mode with a restore; for `output: "replace"`
call `client.detect(...)` yourself, which has no restore), and one idempotency
key cannot be reused across the middleware's protect calls.

## What it does

- `wrapModelCall`: for each model call, the text of the whole outgoing
  conversation, meaning every human, tool and earlier AI message in the request,
  AI tool-call arguments included, goes through `client.protect(...)`. Only the
  request sent to the model is badged. The agent state and checkpoints keep the
  real text. The system prompt is not changed.
- The AI message in the model's response is restored with
  `restore(text, placeholders)`, on its text and its tool-call arguments, before
  the agent, its tools or the caller see it.
- With `responseFormat`, LangChain.js parses `structuredResponse` from the badged
  output inside the handler, so it is restored too (strings, arrays and plain
  objects); if that restore throws, it is left badged and nothing is raised.
- The placeholder map exists only inside that one model call. It is never put in
  agent state, a store, a log or a checkpoint, and nothing is kept on the
  middleware or shared between calls, runs or threads. A follow-up on the same
  thread (with a checkpointer) is protected from scratch, earlier AI answers
  included, so it sends no real details to the model and placeholder numbers
  cannot clash with earlier turns.
- The API takes at most 20,000 characters per call, counted in code points (the
  unit the API counts). When the conversation is longer, the middleware makes one
  protect call per batch of at most 20,000 characters. A single message text over
  20,000 characters is split first: at a blank line, else a line break, else
  other whitespace, never inside a word. The whitespace at a split point is kept
  as it was and is not sent. Each piece or batch is one billed call. A detail cut
  across a split point may be missed (pseudonymisation, not anonymity). Each call
  numbers placeholders from 1, so a name that means a different detail in a later
  call is renamed, for example `[PERSON_1_r2]`: every name the model sees means
  one detail. The same detail keeps its badge across batches: if a later batch
  finds a detail already badged with the same type, it reuses that badge. The badged pieces are joined back with their original whitespace
  before the request is rebuilt.

### What is protected, and what fails closed

- Plain string content and `text` and `text-plain` blocks are protected,
  together with the `title` and `context` of those blocks (top level, `extras` or
  `metadata`), because providers copy them into the request.
- Image, audio and video blocks pass through unchanged. **Text inside media is
  not protected**: a scanned ID or a screenshot reaches the model as it is.
- Any other block in a human or tool message (`file`, `non_standard`, ...) raises
  `OpamiProtectError` before the model call, because it could carry real
  details. Pass `allowUnprotectedBlocks: true` to let such blocks through
  unbadged.
- In AI messages, text blocks and tool-call arguments are protected. Other AI
  blocks, such as reasoning, are never restored, so they still hold only badged
  text (numbered as in the call that made them).
- If Opami Protect fails, or changes the boundaries between the texts of one
  call, the middleware raises and sends nothing to the model. When a later call
  fails, the earlier calls were already billed.
- A run of more than 20,000 characters with no whitespace cannot be split: the
  middleware raises `OpamiProtectError` (a fixed message, with none of the text)
  before any protect call and sends nothing to the model.

## Cost

Every model call protects, and bills, the whole conversation again. An agent
that calls tools makes several model calls per turn, and a long thread sends
more text each turn, so long agent threads cost more per turn. A long message
costs one call per 20,000 characters on every model call.

## Limits

- Only the agent's own model call is protected. Middleware that calls a model of
  its own (summarization, for example) sends the real text to that model.
- Agent state, and so traces of it (LangSmith, for example), keeps the real
  text by design. Only the request sent to the model is badged.
- The restore is an exact match: the model must keep placeholders as written.
- Only an `AIMessage` response is restored; a `Command` returned by an inner
  middleware is passed on as it is.
- Lengths are counted in code points, the unit the API counts.
- Messages in one call are joined with the fixed line `§§ message break §§` (words
  only, so the model does not tag it). A message text that contains that line is
  refused with an `OpamiProtectError` before any call.
<!-- r63-live-check -->
- Batch separator checked against the live API on 2026-12-05: 20/20 samples came back unchanged (opami-protect 0.1.0, langchain-opami 0.1.0).
<!-- /r63-live-check -->

## Develop

```bash
npm install
npm test
```

Tests use a mocked Opami API (through the client's `fetch` option) and a mocked
chat model. They need no keys.

`scripts/live-separator-check.mjs` is a manual check against the live API with a real key, run before a release, and not part of the tests (it costs 20 calls).

## Check the published package

The manual workflow `registry-check.yml` installs a published version from npm
on Node 22 and 26 and runs the README example against the live API with a
stand-in chat model (`scripts/registry-check.mjs`).

<!-- registry-check -->
2026-12-12: `langchain-opami 0.1.0 installed from npm`, registry check PASS on Node 22 and 26, [run](https://github.com/opamiai/langchain-opami-js/actions/runs/49030473857).
<!-- /registry-check -->

Licence: MIT.
