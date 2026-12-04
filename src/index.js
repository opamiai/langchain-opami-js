// opamiProtectMiddleware: hide private data from the model, put it back in the answer.
//
// Placeholders are pseudonymisation, not anonymity: anything Opami Protect
// misses stays in the text, and the rest of the text can still identify a person.
import { createMiddleware } from "langchain";
import { OpamiProtect, OpamiProtectError, restore } from "opami-protect";

export { OpamiProtectError };

/** The most characters the API takes in one call. */
export const MAX_CHARS = 20_000;

const MEDIA_TYPES = new Set(["image", "image_url", "audio", "input_audio", "video"]);
const TEXT_TYPES = new Set(["text", "text-plain"]);
const META_KEYS = ["title", "context"];
const ARGS_KEYS = ["input", "args"];
const REFUSED_OPTIONS = ["output", "seed", "locale", "idempotencyKey", "text"];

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

function replaceAll(text, mapping) {
  const keys = Object.keys(mapping);
  if (keys.length === 0 || !text) return text;
  keys.sort((a, b) => b.length - a.length || (a < b ? -1 : 1));
  const rx = new RegExp(keys.map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "g");
  return text.replace(rx, (m) => mapping[m]);
}

function suffixed(name, n) {
  const last = name.slice(-1);
  return name && "]>)}".includes(last) ? `${name.slice(0, -1)}_r${n}${last}` : `${name}_r${n}`;
}

// The badge type of a name: one outer bracket pair removed, then a trailing _r<digits>,
// then a trailing _<digits>. [PERSON_1_r2] is PERSON, [CREDIT_CARD_1] is CREDIT_CARD.
function badgeType(name) {
  let inner = name;
  const i = "[<({".indexOf(name[0]);
  if (name.length >= 2 && i >= 0 && name.at(-1) === "]>)}"[i]) inner = name.slice(1, -1);
  return inner.replace(/(?:_\d+)?(?:_r\d+)?$/, "");
}

// The names whose tentative reuse must be dropped: a reuse N -> E is dropped when
// another name K in this call ends up as E (its final name) for a different text.
function conflictingReuses(first, renames, reuses) {
  const dropped = new Set();
  for (const n of reuses) {
    const target = renames[n];
    for (const k of Object.keys(first)) {
      if (k !== n && (renames[k] ?? k) === target && first[k] !== first[n]) {
        dropped.add(n);
        break;
      }
    }
  }
  return dropped;
}

// Add one protect call's placeholders to the model call's map. Each protect call
// numbers its placeholders from 1, so a name can stand for a different detail in a
// later batch. A clash is renamed in the new text ([PERSON_1] becomes
// [PERSON_1_r2]) so that every name the model sees means one detail.
// The same detail keeps its badge: when a name's text equals the text of an entry
// already in the map under the same badge type, the name is renamed to that entry
// and no entry is added. The earliest entry of the existing map wins, and only
// existing entries take part. Guard: a reuse is dropped (and the name follows the
// clash rule above) if it would land on a name that this call's text already uses
// for another text; a swap such as [PERSON_1] -> [PERSON_1_r2] with
// [PERSON_2] -> [PERSON_1] is not blocked. The first entry per name wins.
function merge(existing, added) {
  const merged = [...existing];
  const prior = new Map(existing.map((e) => [e.placeholder, e.text]));
  const index = new Map();
  for (const e of existing) {
    const key = `${badgeType(e.placeholder)}\u0000${e.text}`;
    if (!index.has(key)) index.set(key, e.placeholder);
  }
  const first = {};
  for (const p of added) if (!(p.placeholder in first)) first[p.placeholder] = p.text;
  const taken = new Set([...prior.keys(), ...Object.keys(first)]);
  const renames = {};
  const reuses = new Set();
  const entries = new Map(); // name -> entry to add, for names not reused
  const todays = (name, text) => {
    const current = prior.get(name);
    if (current === undefined) return { placeholder: name, text };
    if (current === text) return null;
    let n = 2;
    while (taken.has(suffixed(name, n))) n++;
    const renamed = suffixed(name, n);
    taken.add(renamed);
    renames[name] = renamed;
    return { placeholder: renamed, text };
  };
  for (const [name, text] of Object.entries(first)) {
    const e = index.get(`${badgeType(name)}\u0000${text}`);
    if (e === name) continue;
    if (e !== undefined) {
      renames[name] = e;
      reuses.add(name);
    } else {
      entries.set(name, todays(name, text));
    }
  }
  // Guard, as a second pass over the tentative reuses; the clash renames above count.
  for (const name of conflictingReuses(first, renames, reuses)) {
    delete renames[name];
    entries.set(name, todays(name, first[name]));
  }
  for (const [name] of Object.entries(first)) {
    const entry = entries.get(name);
    if (entry) merged.push(entry);
  }
  return [merged, renames];
}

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
export const _merge = merge;
export const _badgeType = badgeType;
export const _conflictingReuses = conflictingReuses;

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
 * `wrapModelCall` protects the whole request for each model call: the text of
 * every human, tool and earlier AI message goes to `client.protect(...)` (one
 * call per batch of up to 20,000 characters; a longer text is split at whitespace first) and is replaced with the badged text in the
 * request only. Agent state and checkpoints keep the real text. The AI message
 * in the response is restored with `restore(text, placeholders)` before the
 * agent, its tools or the caller see it. The placeholder map exists only inside
 * that one model call.
 *
 * @param {object} [options]
 * @param {OpamiProtect} [options.client] An `OpamiProtect` client. Default: `new OpamiProtect()`, which reads OPAMI_API_KEY.
 * @param {boolean} [options.applyToInput=true] Protect human messages.
 * @param {boolean} [options.applyToToolResults=true] Protect tool messages.
 * @param {boolean} [options.allowUnprotectedBlocks=false] Let blocks other than text and media reach the model unbadged.
 * Any other option, such as `exclude` or `model`, is passed to `client.protect(text, options)` on every call.
 */
export function opamiProtectMiddleware(options = {}) {
  const { client = new OpamiProtect(), applyToInput = true, applyToToolResults = true, allowUnprotectedBlocks = false, ...protectOptions } = options;
  for (const key of REFUSED_OPTIONS) {
    if (key in protectOptions) {
      throw new TypeError(
        `The option ${key} cannot be set on the middleware: protect() always uses placeholders (the only mode ` +
          "that can be restored), and one idempotency key cannot be reused across its several protect calls.",
      );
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
  function restoredStructured(response, placeholders) {
    try {
      const fn = (text) => restore(text, placeholders);
      const messages = response.messages.map((m) => {
        if (isType(m, "ai")) return restored(m, placeholders);
        if (isType(m, "tool") && typeof m.content === "string") return withFields(m, { content: fn(m.content) });
        return m;
      });
      return { ...response, structuredResponse: mapValue(response.structuredResponse, fn), messages };
    } catch {
      return response;
    }
  }

  function restored(response, placeholders) {
    if (placeholders.length > 0 && isObject(response) && "structuredResponse" in response && Array.isArray(response.messages)) {
      return restoredStructured(response, placeholders);
    }
    if (placeholders.length === 0 || !isType(response, "ai")) return response;
    const fn = (text) => restore(text, placeholders);
    const fields = {};
    const content = mapContent(response.content, fn);
    if (JSON.stringify(content) !== JSON.stringify(response.content)) fields.content = content;
    if (response.tool_calls?.length) {
      fields.tool_calls = response.tool_calls.map((c) => ({ ...c, args: mapValue(c.args, fn) }));
    }
    return Object.keys(fields).length > 0 ? withFields(response, fields) : response;
  }

  return createMiddleware({
    name: "OpamiProtectMiddleware",
    wrapModelCall: async (request, handler) => {
      const slots = findSlots(request.messages);
      if (slots.length === 0) return handler(request);
      const [texts, layout] = pieceLayout(slots.map(([, t]) => t)); // before any protect call
      const [separator, groups] = batches(texts);
      let placeholders = [];
      const badged = new Array(texts.length);
      for (const group of groups) {
        const result = await client.protect(group.map((n) => texts[n]).join(separator), protectOptions);
        const parts = result.text.split(separator);
        if (parts.length !== group.length) {
          throw new OpamiProtectError(
            "Opami Protect changed the message boundaries; refusing to send the messages to the model.",
          );
        }
        let renames;
        [placeholders, renames] = merge(placeholders, result.placeholders);
        group.forEach((n, k) => {
          badged[n] = replaceAll(parts[k], renames);
        });
      }
      const rejoined = layout.map((parts) => parts.map(([n, sep]) => (n === null ? "" : badged[n]) + sep).join(""));
      const response = await handler({ ...request, messages: badgedMessages(request.messages, slots, rejoined) });
      return restored(response, placeholders);
    },
  });
}
