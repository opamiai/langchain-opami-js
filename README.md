# langchain-opami

Hide private data before a prompt reaches the model, and put the real details back in the answer. Opami Protect middleware for LangChain.js agents.

It is the JavaScript twin of the Python package `langchain-opami`.

## Placeholders are pseudonymisation, not anonymity

The model sees placeholders such as `[PERSON_1]` instead of names, emails and
other private details. Anything Opami Protect misses stays in the text, and the
rest of the text can still point to a person. Treat the label table and the
restored answer like the original text.

## Install

Needs Node 22+, LangChain.js 1.x and `opami-protect` 0.3.0 or later (installed with the package).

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

```js
opamiProtectMiddleware({
  client, applyToInput = true, applyToToolResults = true, allowUnprotectedBlocks = false,
  conversationKey = "thread_id", sharedConversation = false, maxConversations = 1000,
  labelsInState = false, ...protectOptions,
})
```

Pass your own `OpamiProtect` client from `opami-protect` as `client`. Other options,
such as `exclude: ["email"]` or `model`, go to `conversation.protect(text, options)`
on every call. `output`, `seed`, `locale`, `idempotencyKey`, `labels` and `text`
are refused with a `TypeError`: `protect()` always uses placeholders (the only
mode with a restore; for `output: "replace"` call `client.detect(...)` yourself,
which has no restore), the API refuses a key together with a label table, and the
middleware keeps the table of each conversation itself (use `loadLabels` to start
from a saved one).

## What it does

- `wrapModelCall`: for each model call, the text of the outgoing conversation,
  meaning every human, tool and earlier AI message in the request, AI tool-call
  arguments included, goes through a conversation of the SDK
  (`client.conversation()`). Only the request sent to the model is changed. The
  agent state and checkpoints keep the real text. The system prompt is not
  changed.
- The AI message in the model's response is restored with the label table of the
  conversation, on its text and its tool-call arguments, before the agent, its
  tools or the caller see it.
- With `responseFormat`, LangChain.js parses `structuredResponse` from the masked
  output inside the handler, so it is restored too (strings, arrays and plain
  objects); if that restore throws, it is left masked and nothing is raised.
- The API takes at most 20,000 characters per call, counted in code points (the
  unit the API counts). When the new text is longer, the middleware makes one
  protect call per batch of at most 20,000 characters. A single message text over
  20,000 characters is split first: at a blank line, else a line break, else
  other whitespace, never inside a word. The whitespace at a split point is kept
  as it was and is not sent. Each piece or batch is one billed call. A detail cut
  across a split point may be missed (pseudonymisation, not anonymity). The
  masked pieces are joined back with their original whitespace before the request
  is rebuilt.

## Conversations: the same label for the same person

A label such as `[PERSON_1]` means the same person in every model call of one
conversation: in turn 1 and in turn 5, and in the model call after a tool call. A
first name alone gets the label of the full name when the API links them. The
model call and the restore use one label table.

**What identifies a conversation.** The `thread_id` in the `configurable` of the
run's config, for example
`agent.invoke(input, { configurable: { thread_id: "chat-42" } })`. It is
LangGraph's own conversation id, so a threaded agent needs no extra setting. The
table is kept under `thread_id:chat-42`. Nothing else is read: an id under another
name, such as `conversation_id` or `session_id`, is ignored, so a value a client
sends under another name cannot pick or override a conversation. To use another
source, name it in code: `conversationKey: "session_id"` (another `configurable`
key) or `conversationKey: (request) => ...` (a function that returns the id, or
`undefined`).

**The id must come from your server, never from end-user input.** Whoever can
choose the id can read that conversation's labels, and so the real details in it.
Two runs with the same id share one table, and two different ids never do.

**A run with no id** gets a fresh conversation for that call only. Labels are
consistent inside the call, nothing is kept, and nothing is shared with other
runs. If you want all runs with no id to share one table, pass
`sharedConversation: true`. That puts every user of this middleware object in one
conversation: their real details go into one table, and one user's labels can be
restored into another user's answer. Use it only when one agent object serves one
conversation.

Calls on one conversation run one after another, from masking to storing the
table, so a second call sees the table of the first and a label never means two
values.

**Where the table lives.** In memory in this process, per id, at most
`maxConversations` of them (1,000 by default; the least recently used idle one is
dropped, never one that a call is using). It is never logged and never put in the
model request. Messages that were already masked in a conversation are not sent to
Opami again; the middleware remembers at most 2,000 of them and 500,000
characters of masked text per conversation, oldest dropped first, so memory is at
most `maxConversations` times that plus the tables. A table is capped at the API's
own limits (5,000 entries, 256 KiB of text): a table over the cap makes the call
fail with an `OpamiProtectError` before the model call, since an entry cannot be
dropped without breaking the restore. The table holds the real details, so store it as carefully as the
original text.

**Keeping it.** Memory is gone after a restart. To continue a conversation later:

```js
const middleware = opamiProtectMiddleware();
const saved = middleware.labels("chat-42"); // "chat-42" is the thread_id; a plain object for JSON.stringify
const other = opamiProtectMiddleware();
other.loadLabels(saved, "chat-42"); // in another process
middleware.forget("chat-42"); // "dropped", "pending" or "unknown"
```

`forget(id)` returns `"dropped"` when the table is gone, `"pending"` when a call
is using it (it goes when the last running call ends, and a call that starts after
`forget` starts from an empty table), or `"unknown"` when there was none.

Or let the graph keep it: with `opamiProtectMiddleware({ labelsInState: true })`
the table is a private field of the graph state (`_opamiLabels`), so a LangGraph
checkpointer saves it with the thread and a new process continues with the same
labels. **This writes real personal values (names, emails) into the graph state,
and so into whatever checkpoint store your application uses, and into traces that
show state. It is off by default.** Protect that store like the original messages,
which hold the real text too. With no thread id the table is still written to the
state, the table of that very call, so a state you carry yourself keeps it. When the
table in the state and the one in memory differ (a rewound checkpoint, another
process), the state wins.

`loadLabels` accepts only tables of the shape the SDK issues: placeholders such as
`[PERSON_1]`, text of 1 to 1,000 bytes, at most 5,000 entries and 256 KiB; the whole
table is refused otherwise. Load only tables you saved yourself.

## Upgrading from 0.1

- Needs `opami-protect` `^0.3.0` (installed with the package): `client.conversation()` is not in npm 0.2.x.
- `zod` is now a runtime dependency (the state field of `labelsInState`).
- `labels` is now a refused option (`loadLabels` starts a conversation from a table).
- A run with no `thread_id` gets a fresh table each call: labels are consistent
  inside the call, not across calls. Pass a `thread_id` to keep them across calls.
- Labels change: a returning person is no longer `[PERSON_1_r2]`; they keep their
  first label.
- Messages already masked in a conversation are not sent again, so a thread costs
  less per turn.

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
  blocks, such as reasoning, are never restored, so they still hold only masked
  text.
- If Opami Protect fails, or changes the boundaries between the texts of one
  call, the middleware raises and sends nothing to the model. When a later call
  fails, the earlier calls were already billed.
- A run of more than 20,000 characters with no whitespace cannot be split: the
  middleware raises `OpamiProtectError` (a fixed message, with none of the text)
  before any protect call and sends nothing to the model.

## Cost

Every model call masks the texts of the conversation that Opami has not seen yet,
so a long thread does not bill its old messages again on each turn. An agent that
calls tools makes several model calls per turn, and each sends its new messages:
the tool result, for example. The same text sent twice in one conversation is
masked once. A long message costs one call per 20,000 characters. A conversation
loaded from a saved table, or after a restart, masks its history once more.

## Limits

- Only the agent's own model call is protected. Middleware that calls a model of
  its own (summarization, for example) sends the real text to that model.
- Agent state, and so traces of it (LangSmith, for example), keeps the real
  text by design. Only the request sent to the model is masked.
- The restore is an exact match: the model must keep placeholders as written.
- Streaming: the model's tokens, as `streamMode: "messages"` shows them, are still
  masked; restore runs on the final message, so the restored answer is in the
  `values` and `updates` streams and in the state.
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
