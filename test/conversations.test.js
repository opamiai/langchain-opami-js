// One label per person across the model calls of a conversation (mocked API, no network).
import assert from "node:assert/strict";
import test from "node:test";
import { HumanMessage } from "@langchain/core/messages";
import { tool } from "langchain";
import { z } from "zod";
import { AIMessage, MemorySaver, ask, createAgent, fakeModel, mockClient, opamiProtectMiddleware, sentToModel } from "./helpers.js";
import { _limits as limits } from "../src/index.js";

const NAMES = ["Ana Silva", "Bruno Costa", "Marta Reis"];
const noNames = (sent) => !NAMES.some((n) => sent.join("").includes(n));

function build(client, replies, options = {}, { saver = true } = {}) {
  let model = fakeModel();
  for (const r of replies) model = model.respond(new AIMessage(r));
  const middleware = opamiProtectMiddleware({ client, ...options });
  const agent = createAgent({ model, tools: [], middleware: [middleware], ...(saver ? { checkpointer: new MemorySaver() } : {}) });
  return { agent, model, middleware };
}

test("the same person has one label from turn 1 to turn 5", async () => {
  const { client, calls } = mockClient();
  const { agent, model } = build(client, ["Noted.", "Noted.", "Noted.", "Noted.", "Please call [PERSON_1] and [PERSON_2]."]);

  await ask(agent, "Ana Silva wrote about invoice 2041.");
  await ask(agent, "Bruno Costa will handle it.");
  await ask(agent, "No news today.");
  await ask(agent, "Still waiting.");
  const last = await ask(agent, "Ana Silva called again, Bruno Costa answered.");

  assert.ok(sentToModel(model)[4].includes("[PERSON_1] called again, [PERSON_2] answered."));
  assert.ok(!sentToModel(model).join("").includes("_r2"));
  assert.ok(noNames(sentToModel(model)));
  assert.equal(last.messages.at(-1).content, "Please call Ana Silva and Bruno Costa.");
  // Messages already masked are not sent again.
  assert.ok(!calls[1].text.includes("invoice 2041"));
  assert.ok(!calls[4].text.includes("Ana Silva wrote"));
});

test("a first name alone reuses the label of the full name", async () => {
  const { client, calls } = mockClient();
  const { agent, model } = build(client, ["Hello.", "Hello [PERSON_1]."]);

  await ask(agent, "Marta Reis wants a refund.");
  const result = await ask(agent, "Marta called again.");

  assert.ok(sentToModel(model)[1].includes("[PERSON_1] called again."));
  assert.ok(!sentToModel(model)[1].includes("[PERSON_2]"));
  assert.equal(result.messages.at(-1).content, "Hello Marta Reis.");
  assert.equal(calls[1].labels.entries[0].text, "Marta Reis");
});

test("two threads never share a table", async () => {
  const { client, calls } = mockClient();
  const { agent, model, middleware } = build(client, ["Hi [PERSON_1].", "Hi [PERSON_1]."]);

  const one = await ask(agent, "Ana Silva needs help.", "one");
  const two = await ask(agent, "Bruno Costa needs help.", "two");

  assert.equal(one.messages.at(-1).content, "Hi Ana Silva.");
  assert.equal(two.messages.at(-1).content, "Hi Bruno Costa.");
  assert.ok(sentToModel(model)[1].includes("[PERSON_1] needs help."));
  assert.deepEqual(calls[1].labels, {});
  assert.ok(!JSON.stringify(middleware.labels("two")).includes("Ana Silva"));
  assert.ok(!JSON.stringify(middleware.labels("one")).includes("Bruno Costa"));
});

test("restore after several turns uses the table of the conversation", async () => {
  const { client } = mockClient();
  const { agent, model } = build(client, ["ok", "ok", "[PERSON_3] will phone [PERSON_1] and [PERSON_2] on [PHONE_1]."]);

  await ask(agent, "Ana Silva opened the case.");
  await ask(agent, "Bruno Costa joined it.");
  const result = await ask(agent, "Marta Reis will phone them on 912 345 678.");

  assert.equal(result.messages.at(-1).content, "Marta Reis will phone Ana Silva and Bruno Costa on 912 345 678.");
  assert.ok(noNames(sentToModel(model)) && !sentToModel(model).join("").includes("912 345 678"));
});

test("a tool loop keeps the labels and sends each text once", async () => {
  const { client, calls } = mockClient();
  const received = [];
  const lookup = tool(async ({ name }) => { received.push(name); return "Record: Ana Silva, owner Bruno Costa."; }, {
    name: "lookup", description: "Look up a customer.", schema: z.object({ name: z.string() }),
  });
  const model = fakeModel()
    .respond(new AIMessage({ content: "", tool_calls: [{ name: "lookup", args: { name: "[PERSON_1]" }, id: "c" }] }))
    .respond(new AIMessage("[PERSON_1] is owned by [PERSON_2]."));
  const agent = createAgent({ model, tools: [lookup], middleware: [opamiProtectMiddleware({ client })], checkpointer: new MemorySaver() });

  const result = await ask(agent, "Find Ana Silva.");

  assert.deepEqual(received, ["Ana Silva"]);
  assert.equal(result.messages.at(-1).content, "Ana Silva is owned by Bruno Costa.");
  assert.ok(!calls[1].text.includes("Find"));
  assert.ok(noNames(sentToModel(model)));
});

test("streaming restores the final answer and keeps the labels", async () => {
  const { client } = mockClient();
  const { agent, model } = build(client, ["Hi [PERSON_1].", "Bye [PERSON_1]."]);
  const config = { configurable: { thread_id: "s" }, streamMode: "values" };

  let last;
  for await (const chunk of await agent.stream({ messages: [{ role: "user", content: "Ana Silva here." }] }, config)) last = chunk;
  assert.equal(last.messages.at(-1).content, "Hi Ana Silva.");
  for await (const chunk of await agent.stream({ messages: [{ role: "user", content: "Ana again." }] }, config)) last = chunk;

  assert.equal(last.messages.at(-1).content, "Bye Ana Silva.");
  assert.ok(sentToModel(model)[1].includes("[PERSON_1] again."));
});

test("a saved table can be loaded into another middleware", async () => {
  const { client } = mockClient();
  const first = build(client, ["ok"]);
  await ask(first.agent, "Ana Silva and Bruno Costa met.", "chat-9");
  const saved = JSON.parse(JSON.stringify(first.middleware.labels("chat-9")));
  assert.deepEqual(saved.entries.map((e) => e.placeholder), ["[PERSON_1]", "[PERSON_2]"]);

  const second = build(client, ["Call [PERSON_2]."]);
  second.middleware.loadLabels(saved, "chat-9");
  const result = await ask(second.agent, "Bruno Costa called.", "chat-9");

  assert.ok(sentToModel(second.model)[0].includes("[PERSON_2] called."));
  assert.equal(result.messages.at(-1).content, "Call Bruno Costa.");
  assert.deepEqual(second.middleware.labels("chat-9").entries.slice(0, 2), saved.entries);
  assert.throws(() => second.middleware.loadLabels({ entries: "nope" }, "x"), TypeError);
});

test("the table can live in the graph state", async () => {
  const { client } = mockClient();
  const saver = new MemorySaver();
  const config = { configurable: { thread_id: "kept" } };
  const make = (replies) => {
    let model = fakeModel();
    for (const r of replies) model = model.respond(new AIMessage(r));
    return { model, agent: createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client, labelsInState: true })], checkpointer: saver }) };
  };

  const first = make(["ok"]);
  const out = await first.agent.invoke({ messages: [{ role: "user", content: "Ana Silva and Bruno Costa." }] }, config);
  assert.ok(!("_opamiLabels" in out));
  const stored = (await first.agent.getState(config)).values._opamiLabels;
  assert.deepEqual(stored.entries.map((e) => e.text), ["Ana Silva", "Bruno Costa"]);

  // A new middleware (a restart) has no memory: the checkpointed table gives the labels.
  const second = make(["Call [PERSON_2]."]);
  const result = await second.agent.invoke({ messages: [{ role: "user", content: "Bruno Costa called." }] }, config);

  assert.ok(sentToModel(second.model)[0].includes("[PERSON_2] called."));
  assert.equal(result.messages.at(-1).content, "Call Bruno Costa.");
});

test("without an id each call gets its own conversation and nothing is kept", async () => {
  const { client, calls } = mockClient();
  const { agent, middleware } = build(client, ["Hi [PERSON_1].", "Hi [PERSON_1]."], {}, { saver: false });

  const first = await agent.invoke({ messages: [new HumanMessage("Ana Silva writes.")] });
  const second = await agent.invoke({ messages: [new HumanMessage("Bruno Costa writes.")] });

  assert.equal(first.messages.at(-1).content, "Hi Ana Silva.");
  assert.equal(second.messages.at(-1).content, "Hi Bruno Costa."); // never Ana
  assert.deepEqual(calls[1].labels, {});
  assert.deepEqual(middleware.labels(), {});
  assert.equal(middleware._state.conversations.size, 0);
});

test("a label is consistent inside a call without an id", async () => {
  const { client } = mockClient();
  const { agent, model } = build(client, ["ok"], {}, { saver: false });

  await agent.invoke({ messages: [new HumanMessage("Ana Silva writes."), new HumanMessage("Ana Silva again.")] });

  const sent = sentToModel(model)[0];
  assert.ok(sent.includes("[PERSON_1] writes.") && sent.includes("[PERSON_1] again."));
});

test("sharedConversation is an explicit opt-in", async () => {
  const { client } = mockClient();
  const { agent, model, middleware } = build(client, ["ok", "ok"], { sharedConversation: true }, { saver: false });

  await agent.invoke({ messages: [new HumanMessage("Ana Silva writes.")] });
  await agent.invoke({ messages: [new HumanMessage("Bruno Costa writes.")] });

  assert.ok(sentToModel(model)[1].includes("[PERSON_2] writes."));
  assert.equal(middleware.labels().entries.length, 2);
});

test("only the thread_id is read by default", async () => {
  const { client, calls } = mockClient();
  const { agent, middleware } = build(client, ["ok", "ok", "ok"], {}, { saver: false });
  const run = (text, configurable) => agent.invoke({ messages: [new HumanMessage(text)] }, { configurable });

  await run("Ana Silva one.", { thread_id: "t1" });
  await run("Bruno Costa two.", { conversation_id: "t1", session_id: "t1" }); // ignored: no thread id
  await run("Marta Reis three.", { thread_id: "t1", conversation_id: "other" });

  assert.deepEqual(calls[1].labels, {});
  assert.deepEqual(middleware.labels("t1").entries.map((e) => e.text), ["Ana Silva", "Marta Reis"]);
  assert.deepEqual([...middleware._state.conversations.keys()], ["thread_id:t1"]);
});

test("another key is named in code, or a function names the conversation", async () => {
  const { client } = mockClient();
  const a = build(client, ["ok", "ok"], { conversationKey: "session_id" }, { saver: false });
  for (const configurable of [{ session_id: "s1", thread_id: "x" }, { thread_id: "x" }]) {
    await a.agent.invoke({ messages: [new HumanMessage("Ana Silva writes.")] }, { configurable });
  }
  assert.equal(a.middleware.labels("s1").entries[0].text, "Ana Silva");
  assert.deepEqual([...a.middleware._state.conversations.keys()], ["session_id:s1"]);

  const b = build(client, ["ok", "ok"], { conversationKey: () => "mine" }, { saver: false });
  for (const [thread_id, text] of [["a", "Ana Silva writes."], ["b", "Ana Silva writes again."]]) {
    await b.agent.invoke({ messages: [new HumanMessage(text)] }, { configurable: { thread_id } });
  }
  assert.equal(b.middleware.labels("mine").entries[0].text, "Ana Silva");
  assert.deepEqual(b.middleware.labels("a"), {});
});

const oneValuePerLabel = (middleware, id) => {
  const byLabel = new Map();
  for (const e of middleware.labels(id).entries) byLabel.set(e.placeholder, new Set([...(byLabel.get(e.placeholder) ?? []), e.text]));
  assert.deepEqual([...byLabel.keys()].sort(), ["[PERSON_1]", "[PERSON_2]"]);
  for (const texts of byLabel.values()) assert.equal(texts.size, 1);
};

test("two concurrent calls on one conversation share one table", async () => {
  const { client, calls } = mockClient({ delay: 30 });
  const { agent, middleware } = build(client, ["ok", "ok"], {}, { saver: false });
  const config = { configurable: { thread_id: "c" } };

  await Promise.all([
    agent.invoke({ messages: [new HumanMessage("Ana Silva writes.")] }, config),
    agent.invoke({ messages: [new HumanMessage("Bruno Costa writes.")] }, config),
  ]);

  assert.equal(calls.length, 2);
  assert.equal(Math.max(...calls.map((c) => c.labels.entries?.length ?? 0)), 1); // the second saw the first's table
  oneValuePerLabel(middleware, "c");
});

test("a conversation in use is never evicted, and the bound holds when idle", async () => {
  const { client } = mockClient();
  const { middleware } = build(client, [], { maxConversations: 1 });
  const { acquire, release, conversations, users } = middleware._state;
  const a = acquire("thread_id:a");
  acquire("thread_id:b");

  assert.deepEqual([...conversations.keys()].sort(), ["thread_id:a", "thread_id:b"]);
  assert.equal(acquire("thread_id:a"), a); // the same object: no second table for "a"
  release(a);
  release(a);
  release(conversations.get("thread_id:b"));
  assert.equal(conversations.size, 1);
  assert.equal(users.size, 0);
});

test("conversations in memory are bounded, least recently used first", async () => {
  const { client } = mockClient();
  const { agent, middleware } = build(client, ["ok", "ok", "ok", "ok"], { maxConversations: 2 }, { saver: false });
  for (const thread_id of ["a", "b", "a", "c"]) {
    await agent.invoke({ messages: [new HumanMessage(`Ana Silva writes ${thread_id}.`)] }, { configurable: { thread_id } });
  }
  assert.deepEqual(middleware.labels("b"), {});
  assert.notDeepEqual(middleware.labels("a"), {});
  assert.notDeepEqual(middleware.labels("c"), {});
});

const seed = async (middleware, id) => {
  const held = middleware._state.acquire(`thread_id:${id}`);
  await held.conversation.protect("Ana Silva writes.");
  return held;
};

test("forget returns what it did", async () => {
  const { client } = mockClient();
  const { middleware } = build(client, []);
  assert.equal(middleware.forget("nobody"), "unknown");
  middleware._state.release(await seed(middleware, "x"));
  assert.equal(middleware.forget("x"), "dropped");
  assert.deepEqual(middleware.labels("x"), {});
});

test("forget while a call runs drops the table when that call ends", async () => {
  const { client } = mockClient();
  const { middleware } = build(client, []);
  const running = await seed(middleware, "x");

  assert.equal(middleware.forget("x"), "pending");
  assert.notDeepEqual(middleware.labels("x"), {});
  middleware._state.release(running);

  assert.deepEqual(middleware.labels("x"), {});
  assert.equal(middleware._state.users.size, 0);
  assert.equal(middleware._state.doomed.size, 0);
});

test("a call after forget starts from an empty table", async () => {
  const { client } = mockClient();
  const { middleware } = build(client, []);
  const { acquire, release, conversations, users } = middleware._state;
  const running = await seed(middleware, "x");
  assert.equal(middleware.forget("x"), "pending");

  const later = acquire("thread_id:x");

  assert.notEqual(later, running);
  assert.deepEqual(later.conversation.labels, {});
  release(running); // the old call ends: the new table stays
  assert.equal(conversations.get("thread_id:x"), later);
  assert.equal(users.get("thread_id:x"), 1);
  release(later);
  assert.equal(users.size, 0);
  assert.deepEqual(middleware.labels("x"), {});
});

test("counts stay correct when a table is replaced by a loaded one", async () => {
  const { client } = mockClient();
  const { middleware } = build(client, []);
  const running = await seed(middleware, "x");
  middleware.loadLabels({}, "x");
  assert.equal(middleware._state.users.get("thread_id:x"), 1);

  middleware._state.release(running);

  assert.equal(middleware._state.users.size, 0);
  assert.equal(middleware.forget("x"), "dropped"); // the loaded table was not dropped by the release
});

test("bad options fail at construction", () => {
  const { client } = mockClient();
  assert.throws(() => opamiProtectMiddleware({ client, maxConversations: 0 }), RangeError);
  assert.throws(() => opamiProtectMiddleware({ client, conversationKey: 5 }), TypeError);
});

test("an API failure sends nothing to the model and keeps the table", async () => {
  const { client: inner } = mockClient();
  let fail = false;
  const client = {
    conversation: (saved) => {
      const real = inner.conversation(saved);
      return {
        get labels() { return real.labels; },
        protect: async (text, options) => { if (fail) throw new Error("api down"); return real.protect(text, options); },
      };
    },
  };
  const { agent, model, middleware } = build(client, ["ok", "never sent"]);
  await ask(agent, "Ana Silva writes.");
  const before = middleware.labels("t");

  fail = true;
  await assert.rejects(ask(agent, "Bruno Costa writes."), /api down/);

  assert.equal(model.calls.length, 1);
  assert.deepEqual(middleware.labels("t"), before);
});

test("the table is never logged or shown", async () => {
  const { client } = mockClient();
  const lines = [];
  const originals = {};
  for (const m of ["log", "info", "warn", "error", "debug"]) {
    originals[m] = console[m];
    console[m] = (...a) => lines.push(a.join(" "));
  }
  try {
    const { agent, middleware } = build(client, ["ok"]);
    await ask(agent, "Ana Silva writes from ana.silva@lusomar.example.");
    assert.ok(!lines.join("\n").includes("Ana Silva"));
    assert.ok(!lines.join("\n").includes("ana.silva"));
    assert.ok(!JSON.stringify(middleware, (k, v) => (typeof v === "function" ? undefined : v)).includes("Ana Silva"));
  } finally {
    Object.assign(console, originals);
  }
});

test("the lock makes a second concurrent call reuse what the first masked", async () => {
  const { client, calls } = mockClient({ delay: 30 });
  const { agent } = build(client, ["ok", "ok"], {}, { saver: false });
  const config = { configurable: { thread_id: "c" } };

  await Promise.all([
    agent.invoke({ messages: [new HumanMessage("Ana Silva writes.")] }, config),
    agent.invoke({ messages: [new HumanMessage("Ana Silva writes.")] }, config),
  ]);

  assert.equal(calls.length, 1); // without the lock both calls would send the text
});

test("labelsInState writes the table to the state also when the run has no id", async () => {
  const { client } = mockClient();
  const model = fakeModel().respond(new AIMessage("Hi [PERSON_1]."));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client, labelsInState: true })] });
  const seen = [];
  // No checkpointer and no id: read the state through a streamed "values" snapshot.
  for await (const chunk of await agent.stream({ messages: [{ role: "user", content: "Ana Silva writes." }] }, { streamMode: "values" })) {
    seen.push(chunk);
  }
  const table = seen.at(-1)._opamiLabels ?? seen.at(-1).opamiLabels;
  assert.ok(table, "the table reached the state");
  assert.deepEqual(table.entries.map((e) => e.text), ["Ana Silva"]);
});

test("remembered texts are bounded by count and by size, oldest first", async () => {
  const { client } = mockClient();
  const { middleware } = build(client, []);
  const saved = { ...limits };
  try {
    limits.texts = 2;
    limits.chars = 1_000_000;
    const agent = createAgent({ model: fakeModel().respond(new AIMessage("ok")).respond(new AIMessage("ok")).respond(new AIMessage("ok")).respond(new AIMessage("ok")), tools: [], middleware: [middleware], checkpointer: new MemorySaver() });
    for (const text of ["Ana Silva one.", "Ana Silva two.", "Ana Silva three."]) await ask(agent, text, "m");
    const held = middleware._state.conversations.get("thread_id:m");
    assert.ok(held.masked.size <= 2);
    limits.texts = 100;
    limits.chars = 20;
    await ask(agent, "Ana Silva four, a longer text.", "m");
    assert.ok(held.maskedChars <= 20 || held.masked.size === 0);
  } finally {
    Object.assign(limits, saved);
  }
});

test("a table over the cap fails closed for that call and drops no entry", async () => {
  const { client } = mockClient();
  const { agent, model, middleware } = build(client, ["ok", "never sent"]);
  const saved = { ...limits };
  try {
    limits.entries = 1;
    await ask(agent, "Ana Silva writes.");
    await assert.rejects(ask(agent, "Bruno Costa writes."), (e) => /over the limit of the Opami API/.test(e.message) && !/Bruno|Ana Silva/.test(e.message));
    assert.equal(model.calls.length, 1);
    assert.equal(middleware.labels("t").entries[0].text, "Ana Silva");
    limits.entries = 5000;
    limits.bytes = 5;
    const second = build(client, ["never sent"]);
    await assert.rejects(ask(second.agent, "Ana Silva writes."), /over the limit/);
    assert.equal(second.model.calls.length, 0);
  } finally {
    Object.assign(limits, saved);
  }
});

test("loadLabels refuses a table that is not one the SDK issues", () => {
  const { client } = mockClient();
  const middleware = opamiProtectMiddleware({ client });
  const entry = (placeholder, text) => ({ placeholder, text });
  const bad = [
    { entries: [entry("the", "Ana Silva")] },
    { entries: [entry("[person_1]", "x")] },
    { entries: [entry("[PERSON_0]", "x")] },
    { entries: [entry("[PERSON_1]", "")] },
    { entries: [entry("[PERSON_1]", "x".repeat(1001))] },
    { entries: [entry("[PERSON_1]", 5)] },
    { entries: Array(5001).fill(entry("[PERSON_1]", "x")) },
    { entries: Array(300).fill(entry("[PERSON_1]", "x".repeat(1000))) },
    "nope",
  ];
  for (const table of bad) {
    assert.throws(() => middleware.loadLabels(table, "x"), (e) => (e instanceof TypeError || e instanceof RangeError) && !/Ana Silva/.test(e.message));
    assert.deepEqual(middleware.labels("x"), {});
  }
  middleware.loadLabels({ language: "en", entries: [{ placeholder: "[PERSON_1]", text: "Ana", type: "p" }] }, "x");
  assert.equal(middleware.labels("x").entries[0].text, "Ana");
});
