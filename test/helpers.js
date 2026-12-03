// A mocked Opami Protect API (through the client's fetch option) and a mocked chat model. No network, no keys.
import { AIMessage, createAgent, fakeModel } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import { OpamiProtect } from "opami-protect";
import { opamiProtectMiddleware } from "../src/index.js";

export { AIMessage, fakeModel, MemorySaver, createAgent, opamiProtectMiddleware };

export const TICKET = "Ana Silva wrote from ana.silva@lusomar.example about invoice 2041.";
export const REAL = ["Ana Silva", "ana.silva@lusomar.example", "Bruno Costa", "Marta Reis"];

const PATTERNS = [
  ["PERSON", /Ana Silva|Bruno Costa|Marta Reis/g],
  ["EMAIL", /[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g],
  ["PHONE", /\b\d{3} \d{3} \d{3}\b/g],
];

function detect(body) {
  const { text } = body;
  const exclude = new Set((body.exclude ?? []).map((e) => e.toLowerCase()));
  const found = PATTERNS.filter(([label]) => !exclude.has(label.toLowerCase()))
    .flatMap(([label, rx]) => [...text.matchAll(rx)].map((m) => [m.index, m.index + m[0].length, label, m[0]]))
    .sort((a, b) => a[0] - b[0]);
  const names = new Map();
  const counters = {};
  const placeholders = [];
  const detections = [];
  let out = "";
  let pos = 0;
  for (const [start, end, label, real] of found) {
    const key = `${label}|${real}`;
    if (!names.has(key)) {
      counters[label] = (counters[label] ?? 0) + 1;
      names.set(key, `[${label}_${counters[label]}]`);
      placeholders.push({ placeholder: names.get(key), entity_id: `e${names.size}`, type: label.toLowerCase(), text: real });
    }
    detections.push({ text: real, type: label.toLowerCase(), start, end, entity_id: `e${[...names.keys()].indexOf(key) + 1}` });
    out += text.slice(pos, start) + names.get(key);
    pos = end;
  }
  out += text.slice(pos);
  return { request_id: "req_test", model: body.model, detections, usage: { characters: text.length, cost_eur: "0.001" }, placeholder_text: out, placeholders };
}

/** A client on the mocked API. `calls` collects the request bodies, one per protect call. */
export function mockClient() {
  const calls = [];
  const fetch = async (_url, init) => {
    const body = JSON.parse(init.body);
    calls.push(body);
    return new Response(JSON.stringify(detect(body)), { status: 200, headers: { "content-type": "application/json" } });
  };
  return { client: new OpamiProtect({ apiKey: "opk_test_key", fetch, maxRetries: 0 }), calls };
}

export const sentToModel = (model) => model.calls.map((c) => JSON.stringify(c.messages));

export const ask = (agent, text, thread = "t") =>
  agent.invoke({ messages: [{ role: "user", content: text }] }, { configurable: { thread_id: thread } });
