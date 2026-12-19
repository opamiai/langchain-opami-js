// A mocked Opami Protect API (through the client's fetch option) and a mocked chat model. No network, no keys.
import { AIMessage, createAgent, fakeModel } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import { OpamiProtect } from "opami-protect";
import { opamiProtectMiddleware } from "../src/index.js";

export { AIMessage, fakeModel, MemorySaver, createAgent, opamiProtectMiddleware };

export const TICKET = "Ana Silva wrote from ana.silva@lusomar.example about invoice 2041.";
export const REAL = ["Ana Silva", "ana.silva@lusomar.example", "Bruno Costa", "Marta Reis"];

const PATTERNS = [
  ["PERSON", /Ana Silva|Bruno Costa|Marta Reis|Ana\b|Bruno\b|Marta\b/g],
  ["EMAIL", /[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g],
  ["PHONE", /\b\d{3} \d{3} \d{3}\b/g],
];
// A first name alone has the label of the full name, as the real API does when the full name is in the table.
const FIRST_NAMES = { Ana: "Ana Silva", Bruno: "Bruno Costa", Marta: "Marta Reis" };

// The mocked /v1/detect: finds the PATTERNS and follows the label table rules. A known spelling keeps its
// label, a first name takes the label of its full name when that is in the table, a new detail gets the next
// free [TYPE_n]. The updated table is returned as `labels` when the request had one.
function detect(body) {
  const { text } = body;
  const exclude = new Set((body.exclude ?? []).map((e) => e.toLowerCase()));
  const entries = (body.labels?.entries ?? []).map((e) => ({ ...e }));
  const labelOf = new Map();
  for (const e of entries) if (!labelOf.has(e.text)) labelOf.set(e.text, e.placeholder);
  const found = PATTERNS.filter(([label]) => !exclude.has(label.toLowerCase()))
    .flatMap(([label, rx]) => [...text.matchAll(rx)].map((m) => [m.index, m.index + m[0].length, label, m[0]]))
    .sort((a, b) => a[0] - b[0]);
  const placeholders = [];
  const detections = [];
  let out = "";
  let pos = 0;
  for (const [start, end, label, real] of found) {
    if (!labelOf.has(real)) {
      const full = FIRST_NAMES[real];
      if (full && labelOf.has(full)) labelOf.set(real, labelOf.get(full));
      else {
        const numbers = entries.map((e) => new RegExp(`^\\[${label}_(\\d+)\\]$`).exec(e.placeholder)).filter(Boolean).map((m) => Number(m[1]));
        labelOf.set(real, `[${label}_${Math.max(0, ...numbers) + 1}]`);
      }
      entries.push({ placeholder: labelOf.get(real), text: real, type: label.toLowerCase() });
    }
    const name = labelOf.get(real);
    if (!placeholders.some((p) => p.placeholder === name)) placeholders.push({ placeholder: name, entity_id: name, type: label.toLowerCase(), text: real });
    detections.push({ text: real, type: label.toLowerCase(), start, end, entity_id: name });
    out += text.slice(pos, start) + name;
    pos = end;
  }
  out += text.slice(pos);
  const data = { request_id: "req_test", model: body.model, detections, usage: { characters: text.length, cost_eur: "0.001" }, placeholder_text: out, placeholders };
  if (body.labels) data.labels = { language: "en", entries };
  return data;
}

/** A client on the mocked API. `calls` collects the request bodies, one per protect call. */
export function mockClient({ delay = 0 } = {}) {
  const calls = [];
  const fetch = async (_url, init) => {
    const body = JSON.parse(init.body);
    calls.push(body);
    if (delay) await new Promise((r) => setTimeout(r, delay));
    return new Response(JSON.stringify(detect(body)), { status: 200, headers: { "content-type": "application/json" } });
  };
  return { client: new OpamiProtect({ apiKey: "opk_test_key", fetch, maxRetries: 0 }), calls };
}

export const sentToModel = (model) => model.calls.map((c) => JSON.stringify(c.messages));

export const ask = (agent, text, thread = "t") =>
  agent.invoke({ messages: [{ role: "user", content: text }] }, { configurable: { thread_id: thread } });

/** A client whose conversations run `protect(text, options)`: for tests of the middleware's guards. */
export const stubClient = (protect) => ({ conversation: () => ({ protect, labels: {} }) });
