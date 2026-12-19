// opamiProtectMiddleware: hide private data from the model, put it back in the answer.
//
// Placeholders are pseudonymisation, not anonymity: anything Opami Protect
// misses stays in the text, and the rest of the text can still identify a person.
import { createMiddleware } from "langchain";
import { createHash } from "node:crypto";
import { z } from "zod";
import { OpamiProtect, OpamiProtectError } from "opami-protect";

export { OpamiProtectError };

/** The most characters the API takes in one call. */
export const MAX_CHARS = 20_000;

const MEDIA_TYPES = new Set(["image", "image_url", "audio", "input_audio", "video"]);
const TEXT_TYPES = new Set(["text", "text-plain"]);
const META_KEYS = ["title", "context"];
const ARGS_KEYS = ["input", "args"];
const REFUSED_OPTIONS = ["output", "seed", "locale", "idempotencyKey", "text", "labels"];
/** The conversations kept in memory; the least recently used idle one is dropped beyond this many. */
export const DEFAULT_MAX_CONVERSATIONS = 1_000;
const MAX_MASKED_TEXTS = 2_000;
/** ... and at most this many characters of masked text per conversation, oldest dropped first. */
const MAX_MASKED_CHARS = 500_000;
// The API's own limits for a label table: entries, bytes of entry text in all, bytes per entry.
const MAX_TABLE_ENTRIES = 5_000;
const MAX_TABLE_BYTES = 256 * 1024;
const MAX_ENTRY_BYTES = 1_000;
// The label the SDK issues: bracketed, upper-case type, number.
const LABEL_RE = /^\[[A-Z][A-Z0-9_]*_[1-9][0-9]*\]$/;
const limits = { entries: MAX_TABLE_ENTRIES, bytes: MAX_TABLE_BYTES, texts: MAX_MASKED_TEXTS, chars: MAX_MASKED_CHARS }; // tests may lower these
export const _limits = limits;

// Fail closed when a label table is over the API's limits. The message names no value.
function checkTableSize(table) {
  const entries = table.entries ?? [];
  const bytes = entries.reduce((n, e) => n + Buffer.byteLength(String(e.text ?? "")), 0);
  if (entries.length > limits.entries || bytes > limits.bytes) {
    throw new OpamiProtectError(
      `The label table of this conversation is over the limit of the Opami API (${MAX_TABLE_ENTRIES} entries, ` +
        `${MAX_TABLE_BYTES / 1024} KiB of text), so it cannot be kept whole. Refusing to send the messages to the ` +
        "model. Start a new conversation (a new thread id, or forget() this one).",
    );
  }
}

// Validate a table that an application loads. Rejects the whole table; messages name no value.
function checkLoadedTable(labels) {
  if (!isObject(labels)) throw new TypeError("labels must be an object");
  const entries = labels.entries ?? [];
  if (!Array.isArray(entries)) throw new TypeError("labels.entries must be an array");
  if (entries.length > MAX_TABLE_ENTRIES) throw new RangeError(`labels has more than ${MAX_TABLE_ENTRIES} entries`);
  let total = 0;
  entries.forEach((e, i) => {
    if (!isObject(e)) throw new TypeError(`labels.entries[${i}] must be an object`);
    if (typeof e.placeholder !== "string" || !LABEL_RE.test(e.placeholder)) {
      throw new RangeError(`labels.entries[${i}].placeholder is not a label such as [PERSON_1]`);
    }
    const n = typeof e.text === "string" ? Buffer.byteLength(e.text) : 0;
    if (n < 1 || n > MAX_ENTRY_BYTES) throw new RangeError(`labels.entries[${i}].text must be a string of 1 to ${MAX_ENTRY_BYTES} bytes`);
    total += n;
  });
  if (total > MAX_TABLE_BYTES) throw new RangeError(`labels holds more than ${MAX_TABLE_BYTES / 1024} KiB of text`);
}
/** The key of the runnable config's `configurable` that holds the conversation id, unless named otherwise. */
export const DEFAULT_CONVERSATION_KEY = "thread_id";
/** Graph state field of the label table when `labelsInState` is true (underscore: private to the agent). */
const STATE_KEY = "_opamiLabels";
const SHARED = "shared"; // stored ids always contain a colon, so no id equals this

const isObject = (v) => typeof v === "object" && v !== null && !Array.isArray(v);
const isText = (b) => isObject(b) && TEXT_TYPES.has(b.type) && typeof b.text === "string";
const filled = (s) => typeof s === "string" && s.trim() !== "";

// Every non-blank string inside a JSON-like value, with its path.
function leaves(value, path) {
  if (typeof value === "string") return filled(value) ? [[path, value]] : [];
  if (Array.isArray(value)) return value.flatMap((v, i) => leaves(v, [...path, i]));
  if (isObject(value)) return Object.entries(value).flatMap(([k, v]) => leaves(v, [...path, k]));
  return [];
}

// Apply fn to every string inside a JSON-like value.
function mapValue(value, fn) {
  if (typeof value === "string") return fn(value);
  if (Array.isArray(value)) return value.map((v) => mapValue(v, fn));
  if (isObject(value)) return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, mapValue(v, fn)]));
  return value;
}

// Apply fn to the text and tool-call arguments of a message content.
function mapContent(content, fn) {
  if (typeof content === "string") return fn(content);
  if (!Array.isArray(content)) return content;
  return content.map((block) => {
    if (typeof block === "string") return fn(block);
    if (isText(block)) return { ...block, text: fn(block.text) };
    if (isObject(block) && ARGS_KEYS.some((k) => isObject(block[k]))) {
      return Object.fromEntries(
        Object.entries(block).map(([k, v]) => [k, ARGS_KEYS.includes(k) && isObject(v) ? mapValue(v, fn) : v]),
      );
    }
    return block;
  });
}

// The text of a text block, plus its title and context strings (top level,
// extras or metadata), because providers copy them into the request.
function textBlockSlots(j, block) {
  const slots = [];
  if (filled(block.text)) slots.push([[j, "text"], block.text]);
  for (const key of META_KEYS) if (filled(block[key])) slots.push([[j, key], block[key]]);
  for (const holder of ["extras", "metadata"]) {
    if (!isObject(block[holder])) continue;
    for (const key of META_KEYS) if (filled(block[holder][key])) slots.push([[j, holder, key], block[holder][key]]);
  }
  return slots;
}

// The texts of a human or tool message content that must be protected. Plain
// strings and text blocks are protected, media passes through, and any other
// block raises (it could carry text that would reach the model unbadged).
function inputSlots(content, allowUnprotected) {
  if (typeof content === "string") return filled(content) ? [[[], content]] : [];
  if (!Array.isArray(content)) return [];
  const slots = [];
  content.forEach((block, j) => {
    if (typeof block === "string") {
      if (filled(block)) slots.push([[j], block]);
    } else if (isText(block)) {
      slots.push(...textBlockSlots(j, block));
    } else if (isObject(block) && MEDIA_TYPES.has(block.type)) {
      // no text for the model to read
    } else if (!allowUnprotected) {
      const kind = isObject(block) ? block.type : typeof block;
      throw new OpamiProtectError(
        `Cannot protect a content block of type ${JSON.stringify(kind)}; refusing to send it to the model. ` +
          "Pass allowUnprotectedBlocks: true to let such blocks through unbadged.",
      );
    }
  });
  return slots;
}

// The texts of an AI message content: plain strings, text blocks and tool-call
// arguments. Other AI blocks (reasoning) are never restored, so they hold only badged text.
function aiSlots(content) {
  if (typeof content === "string") return filled(content) ? [[[], content]] : [];
  if (!Array.isArray(content)) return [];
  const slots = [];
  content.forEach((block, j) => {
    if (typeof block === "string") {
      if (filled(block)) slots.push([[j], block]);
    } else if (isText(block)) {
      slots.push(...textBlockSlots(j, block));
    } else if (isObject(block)) {
      for (const key of ARGS_KEYS) if (isObject(block[key])) slots.push(...leaves(block[key], [j, key]));
    }
  });
  return slots;
}

// A copy of node with the string at path replaced by text.
function setIn(node, path, text) {
  if (path.length === 0) return text;
  const [head, ...rest] = path;
  if (Array.isArray(node)) {
    const copy = [...node];
    copy[head] = setIn(node[head], rest, text);
    return copy;
  }
  return { ...node, [head]: setIn(node[head], rest, text) };
}

// A copy of a message with some fields replaced. lc_kwargs is rebuilt too, so
// the real text does not stay behind in the copy that goes to the model.
function withFields(message, fields) {
  return new message.constructor({ ...message.lc_kwargs, ...fields });
}

// A function that puts the real details back from a label table: the first entry of a label gives its
// text, matching is exact, longest label first, one pass. The pattern is built once.
function makeRestore(table) {
  const mapping = new Map();
  for (const e of table.entries ?? []) if (e.placeholder && !mapping.has(e.placeholder)) mapping.set(e.placeholder, e.text);
  if (mapping.size === 0) return (text) => text;
  const keys = [...mapping.keys()].sort((a, b) => b.length - a.length || (a < b ? -1 : 1));
  const rx = new RegExp(keys.map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "g");
  return (text) => (text ? text.replace(rx, (m) => mapping.get(m)) : text);
}

const digest = (text) => createHash("sha256").update(text).digest("hex");

// Length in code points, the unit the API counts.
function cpLength(text) {
  let n = 0;
  for (const _ of text) n++;
  return n;
}

const TOO_LONG =
  "A message text has more than 20,000 characters with no whitespace, so it cannot be split for Opami Protect. " +
  "Refusing to send it to the model.";

// Split a text for the API's limit of MAX_CHARS code points per call. Returns
// [piece, separator] pairs; joining piece + separator gives the text back. A cut is
// made only at the start of a whole whitespace run that starts at or before
// pos + MAX_CHARS: the last run holding a blank line, else the last run holding a
// line break, else the last run. The run is the separator, kept verbatim and never
// sent, so no word (and no surrogate pair) is cut. Throws a fixed message, with none
// of the text, when more than MAX_CHARS code points have no whitespace.
function splitText(text) {
  if (text.length <= MAX_CHARS) return [[text, ""]];
  // units[i] is the UTF-16 offset of code point i; units[total] is text.length.
  const units = [];
  for (let u = 0; u < text.length; u += text.codePointAt(u) > 0xffff ? 2 : 1) units.push(u);
  const total = units.length;
  units.push(text.length);
  if (total <= MAX_CHARS) return [[text, ""]];
  const cpIndex = (unit) => {
    let lo = 0;
    let hi = total;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (units[mid] < unit) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const pairs = [];
  let pos = 0; // code points
  while (total - pos > MAX_CHARS) {
    const limit = units[pos + MAX_CHARS];
    const rx = /\s+/gu;
    rx.lastIndex = units[pos];
    let last = null;
    let lastNewline = null;
    let lastBlank = null;
    for (let run = rx.exec(text); run !== null && run.index <= limit; run = rx.exec(text)) {
      last = run;
      if (run[0].includes("\n")) {
        lastNewline = run;
        if (/\r?\n[ \t]*\r?\n/.test(run[0])) lastBlank = run;
      }
    }
    const chosen = lastBlank ?? lastNewline ?? last;
    if (chosen === null) throw new OpamiProtectError(TOO_LONG);
    pairs.push([text.slice(units[pos], chosen.index), chosen[0]]);
    pos = cpIndex(chosen.index + chosen[0].length);
  }
  if (pos < total) pairs.push([text.slice(units[pos]), ""]);
  return pairs;
}

// Test-only export; not part of the public API.
export const _splitText = splitText;
export const _REFUSED_OPTIONS = REFUSED_OPTIONS;

// The fixed line that joins texts in one call: words only, so the model never tags
// it (the old random [[opami-<hex>]] id was; R-63). Byte-equal to langchain-opami's.
const BATCH_SEPARATOR = "\n§§ message break §§\n";

// The delimiter, and the texts' indexes grouped into
// batches of at most MAX_CHARS code points, delimiters included. The texts are the
// pieces made by splitText, so none is over MAX_CHARS; the check stays as defence. A text that contains the
// delimiter is refused, since a fixed line cannot be redrawn. Lengths count code points, the unit the API counts.
function batches(texts) {
  const lengths = texts.map(cpLength);
  for (const n of lengths) {
    if (n > MAX_CHARS) {
      throw new OpamiProtectError(
        `A message text is ${n} characters long; Opami Protect takes at most ${MAX_CHARS} characters per call. ` +
          "Refusing to send it to the model.",
      );
    }
  }
  const separator = BATCH_SEPARATOR;
  if (texts.some((t) => t.includes(separator))) {
    throw new OpamiProtectError(
      "A message text contains the line Opami Protect uses to join messages " +
        "(§§ message break §§). Refusing to send it to the model.",
    );
  }
  const groups = [];
  let size = 0;
  lengths.forEach((n, i) => {
    if (groups.length > 0 && size + separator.length + n <= MAX_CHARS) {
      groups[groups.length - 1].push(i);
      size += separator.length + n;
    } else {
      groups.push([i]);
      size = n;
    }
  });
  return [separator, groups];
}

// Test-only export (scripts/live-separator-check.mjs and its tests); not part of the public API.
export { batches as _batches };

// Split every slot text. Returns the pieces to send ("" is never sent) and, for each
// slot, its [piece index or null, separator] pairs for rejoining.
function pieceLayout(texts) {
  const pieces = [];
  const layout = texts.map((text) =>
    splitText(text).map(([piece, sep]) => {
      if (piece === "") return [null, sep];
      pieces.push(piece);
      return [pieces.length - 1, sep];
    }),
  );
  return [pieces, layout];
}

function isType(message, type) {
  return message?.type === type || message?._getType?.() === type;
}

/**
 * Hide private data from the model with Opami Protect, and put it back in the answer.
 *
 * `wrapModelCall` protects the request for each model call: the text of every human, tool and earlier AI
 * message goes through a conversation of the SDK (`client.conversation()`, one call per batch of up to
 * 20,000 characters; a longer text is split at whitespace first) and is replaced with the masked text in the
 * request only. Agent state and checkpoints keep the real text. The AI message in the response is restored
 * with the conversation's label table before the agent, its tools or the caller see it.
 *
 * One conversation keeps one label table: the same person gets the same label in every model call of it, and a
 * message masked before is not sent again. A conversation is named by `thread_id` in the `configurable` of the
 * run's config (stored as `thread_id:<id>`); `conversationKey` names another `configurable` key or is a
 * function `(request) => id | undefined`. No other key is read. The id must come from your server, never from
 * end-user input: whoever can choose it can read that conversation's labels. A run with no id gets a fresh
 * conversation for that call only, kept nowhere; `sharedConversation: true` makes all such runs share one table
 * kept on this object. Calls on one conversation run one after another. The tables live in memory, at most
 * `maxConversations` (least recently used idle one dropped, never one in use), and are never logged. The
 * returned middleware has `labels(id)`, `loadLabels(labels, id)` and `forget(id)`; `labelsInState: true` keeps
 * the table in the graph state (`_opamiLabels`) so a checkpointer saves it.
 *
 * @param {object} [options]
 * @param {OpamiProtect} [options.client] An `OpamiProtect` client (opami-protect 0.3.0 or later). Default: `new OpamiProtect()`, which reads OPAMI_API_KEY.
 * @param {boolean} [options.applyToInput=true] Protect human messages.
 * @param {boolean} [options.applyToToolResults=true] Protect tool messages.
 * @param {boolean} [options.allowUnprotectedBlocks=false] Let blocks other than text and media reach the model unmasked.
 * @param {string | ((request: object) => string | undefined)} [options.conversationKey="thread_id"]
 * @param {boolean} [options.sharedConversation=false]
 * @param {number} [options.maxConversations=1000]
 * @param {boolean} [options.labelsInState=false]
 * Any other option, such as `exclude` or `model`, is passed to `conversation.protect(text, options)` on every call.
 */
export function opamiProtectMiddleware(options = {}) {
  const {
    client = new OpamiProtect(),
    applyToInput = true,
    applyToToolResults = true,
    allowUnprotectedBlocks = false,
    conversationKey = DEFAULT_CONVERSATION_KEY,
    sharedConversation = false,
    maxConversations = DEFAULT_MAX_CONVERSATIONS,
    labelsInState = false,
    ...protectOptions
  } = options;
  for (const key of REFUSED_OPTIONS) {
    if (key in protectOptions) {
      throw new TypeError(
        `The option ${key} cannot be set on the middleware: protect() always uses placeholders (the only mode ` +
          "that can be restored), one idempotency key cannot be reused across its several protect calls, and the " +
          "middleware keeps the label table of each conversation itself (use loadLabels to start from a saved one).",
      );
    }
  }
  if (!Number.isInteger(maxConversations) || maxConversations < 1) throw new RangeError("maxConversations must be an integer of at least 1");
  if (typeof conversationKey !== "string" && typeof conversationKey !== "function") {
    throw new TypeError("conversationKey must be a string or a function");
  }
  const sourceName = typeof conversationKey === "string" ? conversationKey : "custom";

  // --- Conversations: store key, lock, use count.
  const conversations = new Map(); // store key -> held, least recently used first
  const users = new Map(); // store key -> calls using it now (counted per key, not per object)
  const doomed = new Set(); // keys marked by forget() while in use: the last release drops them
  const newHeld = (saved, key = null) => ({ conversation: client.conversation(saved), masked: new Map(), maskedChars: 0, queue: Promise.resolve(), key });
  const inUse = (key) => (users.get(key) ?? 0) > 0;

  const storedKey = (id) => (id === undefined || id === null || id === "" ? (sharedConversation ? SHARED : null) : `${sourceName}:${id}`);

  function keyOf(request) {
    const id = typeof conversationKey === "function" ? conversationKey(request) : request.runtime?.configurable?.[conversationKey];
    return storedKey(id === undefined || id === null ? null : String(id));
  }

  // Drop idle conversations, least recently used first, beyond the bound. A conversation in use stays.
  function evict() {
    for (const key of [...conversations.keys()]) {
      if (conversations.size <= maxConversations) break;
      if (!inUse(key)) conversations.delete(key);
    }
  }

  // The conversation of a store key, marked as in use until release(). No key: a fresh one that is kept nowhere.
  // A key marked by forget() while in use starts a fresh table.
  function acquire(key, saved) {
    if (saved) checkLoadedTable(saved);
    if (key === null) return newHeld(saved);
    let held = conversations.get(key);
    const differs = held && saved && !inUse(key) && JSON.stringify(held.conversation.labels) !== JSON.stringify(saved);
    if (!held || differs || doomed.has(key)) {
      held = newHeld(doomed.has(key) ? undefined : saved, key);
      doomed.delete(key);
    }
    conversations.delete(key); // move to the most recently used end
    conversations.set(key, held);
    users.set(key, (users.get(key) ?? 0) + 1);
    evict();
    return held;
  }

  function release(held) {
    const key = held.key;
    if (key === null) return;
    const left = (users.get(key) ?? 1) - 1;
    if (left > 0) users.set(key, left);
    else {
      users.delete(key);
      if (doomed.delete(key)) conversations.delete(key);
    }
    evict();
  }

  // One call at a time on a conversation, from masking to storing the table (a promise queue).
  async function exclusive(held, fn) {
    const previous = held.queue;
    let done;
    held.queue = new Promise((resolve) => {
      done = resolve;
    });
    await previous;
    try {
      return await fn();
    } finally {
      done();
    }
  }

  function findSlots(messages) {
    const slots = [];
    messages.forEach((m, i) => {
      const add = (field, list) => list.forEach(([p, t]) => slots.push([[i, field, p], t]));
      if (isType(m, "ai")) {
        add("content", aiSlots(m.content));
        (m.tool_calls ?? []).forEach((call, k) => add("tool_calls", leaves(call.args, [k, "args"])));
      } else if (isType(m, "system")) {
        // the system prompt is not changed
      } else if (isType(m, "human") || (isType(m, "generic") && m.role === "user")) {
        if (applyToInput) add("content", inputSlots(m.content, allowUnprotectedBlocks));
      } else if (isType(m, "tool") || isType(m, "function")) {
        if (applyToToolResults) add("content", inputSlots(m.content, allowUnprotectedBlocks));
      } else {
        // any other message reaches the model too, so it is always protected
        add("content", inputSlots(m.content, allowUnprotectedBlocks));
      }
    });
    return slots;
  }

  function badgedMessages(messages, slots, badged) {
    const fields = new Map();
    slots.forEach(([[i, field, path]], n) => {
      const key = `${i}:${field}`;
      if (!fields.has(key)) fields.set(key, [i, field, messages[i][field]]);
      const entry = fields.get(key);
      entry[2] = setIn(entry[2], path, badged[n]);
    });
    const updates = new Map();
    for (const [i, field, value] of fields.values()) updates.set(i, { ...updates.get(i), [field]: value });
    return messages.map((m, i) => (updates.has(i) ? withFields(m, updates.get(i)) : m));
  }

  // The handler parses a responseFormat from the badged output and returns
  // { structuredResponse, messages } instead of an AI message. Restore both with
  // the same string map. If anything throws, the result is left badged.
  function restoredStructured(response, table) {
    try {
      const fn = makeRestore(table);
      const messages = response.messages.map((m) => {
        if (isType(m, "ai")) return restored(m, table);
        if (isType(m, "tool") && typeof m.content === "string") return withFields(m, { content: fn(m.content) });
        return m;
      });
      return { ...response, structuredResponse: mapValue(response.structuredResponse, fn), messages };
    } catch {
      return response;
    }
  }

  function restored(response, table) {
    const known = (table.entries ?? []).length > 0;
    if (known && isObject(response) && "structuredResponse" in response && Array.isArray(response.messages)) {
      return restoredStructured(response, table);
    }
    if (!known || !isType(response, "ai")) return response;
    const fn = makeRestore(table);
    const fields = {};
    const content = mapContent(response.content, fn);
    if (JSON.stringify(content) !== JSON.stringify(response.content)) fields.content = content;
    if (response.tool_calls?.length) {
      fields.tool_calls = response.tool_calls.map((c) => ({ ...c, args: mapValue(c.args, fn) }));
    }
    return Object.keys(fields).length > 0 ? withFields(response, fields) : response;
  }

  async function wrapModelCall(request, handler) {
    const slots = findSlots(request.messages);
    if (slots.length === 0) return handler(request);
    const held = acquire(keyOf(request), labelsInState ? request.state?.[STATE_KEY] : undefined);
    try {
      const { masked, table } = await exclusive(held, async () => {
        const all = slots.map(([, t]) => t);
        const keys = all.map(digest);
        const known = new Map(); // masked text of the texts masked before (copied now)
        const todo = new Map();
        all.forEach((t, i) => {
          if (known.has(keys[i]) || todo.has(keys[i])) return;
          if (held.masked.has(keys[i])) known.set(keys[i], held.masked.get(keys[i]));
          else todo.set(keys[i], t);
        });
        const sent = [...todo.values()];
        const [texts, layout] = pieceLayout(sent); // before any protect call
        const [separator, groups] = batches(texts);
        const badged = new Array(texts.length);
        for (const group of groups) {
          const result = await held.conversation.protect(group.map((n) => texts[n]).join(separator), protectOptions);
          const parts = result.text.split(separator);
          if (parts.length !== group.length) {
            throw new OpamiProtectError(
              "Opami Protect changed the message boundaries; refusing to send the messages to the model.",
            );
          }
          group.forEach((n, k) => {
            badged[n] = parts[k];
          });
        }
        const rejoined = layout.map((parts) => parts.map(([n, sep]) => (n === null ? "" : badged[n]) + sep).join(""));
        const fresh = new Map([...todo.keys()].map((k, i) => [k, rejoined[i]]));
        const maskedTexts = keys.map((k) => fresh.get(k) ?? known.get(k));
        for (const [k, v] of new Map([...known, ...fresh])) {
          held.maskedChars -= held.masked.get(k)?.length ?? 0;
          held.masked.delete(k);
          held.masked.set(k, v);
          held.maskedChars += v.length;
        }
        while (held.masked.size > 0 && (held.masked.size > limits.texts || held.maskedChars > limits.chars)) {
          const [oldest, text] = held.masked.entries().next().value;
          held.masked.delete(oldest);
          held.maskedChars -= text.length;
        }
        const table = held.conversation.labels;
        checkTableSize(table);
        return { masked: maskedTexts, table };
      });
      const response = await handler({ ...request, messages: badgedMessages(request.messages, slots, masked) });
      const answer = restored(response, table);
      if (labelsInState) {
        // The table of this very call, found again by afterModel through the message it produced. This is
        // how a run with no id still gets its table into the state (no table is shared between runs).
        for (const m of [answer, ...(Array.isArray(answer?.messages) ? answer.messages : [])]) {
          if (m && typeof m === "object") callTables.set(m, table);
        }
      }
      return answer;
    } finally {
      release(held);
    }
  }

  const callTables = new WeakMap(); // response message -> the label table of the call that made it
  const config = { name: "OpamiProtectMiddleware", wrapModelCall };
  if (labelsInState) {
    config.stateSchema = z.object({ [STATE_KEY]: z.record(z.string(), z.any()).optional() });
    // Write the table to the state after each model call, so a checkpointer keeps it with the thread.
    config.afterModel = (state, runtime) => {
      const key = keyOf({ messages: state.messages, state, runtime });
      if (key === null) {
        const table = callTables.get(state.messages?.at(-1) ?? {});
        return table ? { [STATE_KEY]: table } : undefined;
      }
      const held = conversations.get(key);
      return held ? { [STATE_KEY]: held.conversation.labels } : undefined;
    };
  }
  const middleware = createMiddleware(config);

  // The table of a conversation: a plain object for JSON.stringify. It holds the real details.
  middleware.labels = (id) => {
    const key = storedKey(id);
    return key !== null && conversations.has(key) ? conversations.get(key).conversation.labels : {};
  };
  // Start (or replace) a conversation from a saved table. Calls running now keep the table they started with.
  middleware.loadLabels = (labels, id) => {
    checkLoadedTable(labels);
    const key = storedKey(id);
    if (key === null) throw new Error("loadLabels needs a conversation id, or sharedConversation: true");
    const fresh = newHeld(labels, key); // throws TypeError when labels is not a table
    conversations.delete(key);
    conversations.set(key, fresh);
    doomed.delete(key);
    evict();
  };
  // Drop a conversation from memory. Returns "dropped" (gone now), "pending" (a call is using it: it goes when
  // the last running call ends, and a call that starts after forget starts from an empty table) or "unknown".
  middleware.forget = (id) => {
    const key = storedKey(id);
    if (key === null || !conversations.has(key)) return "unknown";
    if (inUse(key)) {
      doomed.add(key);
      return "pending";
    }
    conversations.delete(key);
    return "dropped";
  };
  // Internals for the tests.
  middleware._state = { conversations, users, doomed, acquire, release };
  return middleware;
}
