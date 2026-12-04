# Draft: LangChain.js docs PR (not opened; for Greg to review)

Do not open until Greg says go. It needs `langchain-opami` published on npm first.

**Target:** the LangChain docs repo (`langchain-ai/docs`), the JavaScript
integrations page for agent middleware. Check the current path and template when
opening. The Python package has its own draft in the `langchain-opami` repo.

**Title:** Add Opami Protect to JavaScript agent middleware integrations

**Body:**

This adds `langchain-opami`, a community middleware package, to the list of
middleware integrations.

`opamiProtectMiddleware()` is built with `createMiddleware` and hides private
data from the model with Opami Protect, then puts it back in the answer:

- `wrapModelCall` sends the whole outgoing conversation (human, tool and earlier
  AI messages) through Opami Protect for each model call and replaces the text
  with placeholders (for example `[PERSON_1]`) in the request only. The agent
  state and checkpoints keep the real text.
- The AI message in the response is restored before the agent, its tools or the
  caller see it.
- The placeholder map lives only inside one model call; it is never stored in
  state or a checkpoint. A follow-up on the same thread is protected again from
  scratch, earlier AI answers included.
- Conversations and single messages over 20,000 characters are protected in several calls.
  A long message is split at a blank line, else a line break, else whitespace; the
  whitespace is kept and not sent. Each piece or batch is one billed call, and a
  detail cut at a split may be missed. A run of over 20,000 characters with no
  whitespace raises before the model is called.
- `text` and `text-plain` blocks (with their `title` and `context`) are
  protected; image, audio and video pass through, so text inside media is not
  protected. Any other block raises before the model call unless
  `allowUnprotectedBlocks: true`.
- Put it last in the `middleware` array, so it wraps the model call most closely.
- Every model call protects, and bills, the whole conversation again, so long
  agent threads cost more per turn. A long message costs one call per 20,000
  characters on every model call.

```bash
npm install langchain-opami
```

```js
import { createAgent } from "langchain";
import { opamiProtectMiddleware } from "langchain-opami";

const agent = createAgent({
  model: "openai:gpt-6-luna",
  tools: [],
  middleware: [opamiProtectMiddleware()], // reads OPAMI_API_KEY
});
```

Needs Node 22+, LangChain.js 1.x and an Opami Protect API key. Placeholders are
pseudonymisation, not anonymity.

Package: https://www.npmjs.com/package/langchain-opami
Source: https://github.com/opamiai/langchain-opami-js
Licence: MIT.

**Checklist for the day it is opened**
- [ ] Package is on npm and the repo is public.
- [ ] Model name in the snippet is current.
- [ ] Page path and format match LangChain's current contribution guide.
