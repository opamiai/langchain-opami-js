import assert from "node:assert/strict";
import test from "node:test";
import { HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "langchain";
import { z } from "zod";
import { AIMessage, MemorySaver, REAL, TICKET, ask, createAgent, fakeModel, mockClient, opamiProtectMiddleware, sentToModel, stubClient } from "./helpers.js";
import { readFileSync } from "node:fs";
import { MAX_CHARS, OpamiProtectError, _REFUSED_OPTIONS, _splitText } from "../src/index.js";

const noReal = (sent) => sent.every((s) => !REAL.some((r) => s.includes(r)));

test("the model gets only badged text and the answer has the real details", async () => {
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("Dear [PERSON_1], we will write to [EMAIL_1]."));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  const result = await ask(agent, TICKET);

  const sent = sentToModel(model);
  assert.equal(sent.length, 1);
  assert.ok(sent[0].includes("[PERSON_1]") && sent[0].includes("[EMAIL_1]"));
  assert.ok(noReal(sent));
  assert.equal(result.messages.at(-1).content, "Dear Ana Silva, we will write to ana.silva@lusomar.example.");
  assert.equal(calls.length, 1);
  assert.equal(calls[0].output, "placeholders");
  assert.equal(result.messages[0].content, TICKET); // state keeps the real text
  assert.ok(!("opami_placeholders" in result));
});

test("a tool loop: tool args are restored, tool results and earlier AI messages are badged", async () => {
  const { client, calls } = mockClient();
  const received = [];
  const lookup = tool(
    async ({ email }) => {
      received.push(email);
      return "Customer record: Bruno Costa is the account owner.";
    },
    { name: "lookup", description: "Look up a customer by email.", schema: z.object({ email: z.string() }) },
  );
  const model = fakeModel()
    .respondWithTools([{ name: "lookup", args: { email: "[EMAIL_1]" }, id: "c1" }])
    .respond(new AIMessage("[PERSON_1] asked; the owner is [PERSON_2]."));
  const agent = createAgent({ model, tools: [lookup], middleware: [opamiProtectMiddleware({ client })] });

  const result = await ask(agent, TICKET);

  assert.deepEqual(received, ["ana.silva@lusomar.example"]); // the tool ran with the real email
  const sent = sentToModel(model);
  assert.equal(sent.length, 2);
  assert.ok(noReal(sent)); // not even the model's own earlier tool call
  assert.ok(sent[1].includes("[EMAIL_1]") && sent[1].includes("[PERSON_2]"));
  assert.ok(calls[1].text.includes("ana.silva@lusomar.example")); // the whole conversation is protected again
  assert.equal(calls.length, 2); // one protect call per model call
  assert.equal(result.messages.at(-1).content, "Ana Silva asked; the owner is Bruno Costa.");
  assert.equal(result.messages[0].content, TICKET);
});

test("a second run on the same thread sends only badged text, the earlier AI answer included", async () => {
  const { client, calls } = mockClient();
  const model = fakeModel()
    .respond(new AIMessage("Dear [PERSON_1], we will write to [EMAIL_1]."))
    .respond(new AIMessage("Yes, [PERSON_1] and [PERSON_2] will both get a call."));
  const checkpointer = new MemorySaver();
  const agent = createAgent({ model, tools: [], checkpointer, middleware: [opamiProtectMiddleware({ client })] });

  const first = await ask(agent, TICKET);
  assert.equal(first.messages.at(-1).content, "Dear Ana Silva, we will write to ana.silva@lusomar.example.");
  const second = await ask(agent, "Please also call Bruno Costa.");

  const sent = sentToModel(model);
  assert.equal(sent.length, 2);
  assert.ok(noReal(sent), "no real detail reached the model");
  // The earlier AI answer is sent badged: it carried real details in state.
  assert.ok(calls[1].text.includes("Dear Ana Silva, we will write to ana.silva@lusomar.example."));
  assert.ok(!sent[1].includes("Dear Ana Silva"));
  assert.ok(sent[1].includes("[PERSON_2]")); // numbering is fresh for this call
  assert.equal(second.messages.at(-1).content, "Yes, Ana Silva and Bruno Costa will both get a call.");
  // State and checkpoints keep real text and no placeholder map.
  assert.equal(second.messages[1].content, "Dear Ana Silva, we will write to ana.silva@lusomar.example.");
  const tuple = await checkpointer.getTuple({ configurable: { thread_id: "t" } });
  assert.ok(!JSON.stringify(tuple.checkpoint).toLowerCase().includes("opami"));
  assert.ok(!JSON.stringify(tuple.checkpoint).includes("placeholders"));
});

test("a conversation over 20,000 characters is protected in several calls with no clashing names", async () => {
  const { client, calls } = mockClient();
  const filler = "x".repeat(11_000);
  const model = fakeModel().respond(new AIMessage("[PERSON_1], [PERSON_2] and [PERSON_3]"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });
  const message = (name) => new HumanMessage(`${name} ${filler}`);

  const result = await agent.invoke({ messages: [message("Ana Silva"), message("Bruno Costa"), message("Marta Reis")] });

  assert.equal(calls.length, 3);
  for (const c of calls) assert.ok(c.text.length <= MAX_CHARS);
  const sent = sentToModel(model);
  assert.ok(noReal(sent));
  assert.ok(sent[0].includes("[PERSON_2]") && sent[0].includes("[PERSON_3]") && !sent[0].includes("_r2"));
  assert.equal(result.messages.at(-1).content, "Ana Silva, Bruno Costa and Marta Reis");
});

const CONVERSATION = (tool_text) => [
  new HumanMessage("Look up the file."),
  new AIMessage({ content: "", tool_calls: [{ name: "lookup", args: {}, id: "c1" }] }),
  new ToolMessage({ content: tool_text, tool_call_id: "c1" }),
];
const BIG = () => ["Ana Silva", "Bruno Costa", "Marta Reis"].map((n) => `${n} ${"x".repeat(14_000)}`).join("\n\n");
const cp = (s) => [...s].length;

test("a 45,000-character tool message is split at blank lines and protected in three calls", async () => {
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("[PERSON_1], [PERSON_2] and [PERSON_3]"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });
  const big = BIG();
  assert.ok(big.length > 40_000);

  const result = await agent.invoke({ messages: CONVERSATION(big) });

  assert.equal(model.calls.length, 1);
  assert.equal(calls.length, 3);
  for (const c of calls) assert.ok(cp(c.text) <= MAX_CHARS);
  const sent = sentToModel(model);
  assert.ok(noReal(sent));
  assert.equal(model.calls[0].messages[2].content.split("\n\n").length, 3); // separators kept
  assert.ok(sent[0].includes("[PERSON_2]") && sent[0].includes("[PERSON_3]") && !sent[0].includes("_r2"));
  assert.equal(result.messages.at(-1).content, "Ana Silva, Bruno Costa and Marta Reis");
});

test("an unsplittable run raises the fixed message before any protect or model call", async () => {
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("never"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  await assert.rejects(ask(agent, "Ana Silva " + "x".repeat(20_001)), (e) => {
    assert.equal(
      e.message,
      "A message text has more than 20,000 characters with no whitespace, so it cannot be split for Opami Protect. Refusing to send it to the model.",
    );
    return true;
  });
  assert.equal(calls.length, 0);
  assert.equal(model.calls.length, 0);
});

test("emoji text is split and counted in code points", async () => {
  const word = "\u{1F600}".repeat(9);
  const body = Array.from({ length: 3000 }, () => word).join(" "); // 29,999 code points
  const text = `Ana Silva ${body}`;
  assert.ok(text.length > 40_000 && cp(text) < 30_100);
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("Hello [PERSON_1]"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  const result = await ask(agent, text);

  assert.equal(calls.length, 2);
  for (const c of calls) {
    assert.ok(cp(c.text) <= MAX_CHARS);
    assert.ok(c.text.isWellFormed());
  }
  assert.ok(noReal(sentToModel(model)));
  assert.equal(result.messages.at(-1).content, "Hello Ana Silva");

  // one 20,000-code-point word with no whitespace is one call, not an error
  const one = mockClient();
  const model2 = fakeModel().respond(new AIMessage("ok"));
  const agent2 = createAgent({ model: model2, tools: [], middleware: [opamiProtectMiddleware({ client: one.client })] });
  await ask(agent2, "\u{1F600}".repeat(MAX_CHARS));
  assert.equal(one.calls.length, 1);
});

test("an error on the second protect call means no model call", async () => {
  const { client: inner, calls } = mockClient();
  let n = 0;
  const client = {
    conversation: (saved) => {
      const real = inner.conversation(saved);
      return {
        labels: {},
        protect: async (text, options) => {
          if (++n === 2) throw new OpamiProtectError("second call down");
          return real.protect(text, options);
        },
      };
    },
  };
  const model = fakeModel().respond(new AIMessage("never"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  await assert.rejects(agent.invoke({ messages: CONVERSATION(BIG()) }), /second call down/);
  assert.equal(calls.length, 1); // the first batch was already sent
  assert.equal(model.calls.length, 0);
});

test("splitText: rejoin, preference order, kept separators and limits", () => {
  const rejoin = (pairs) => pairs.map(([p, s]) => p + s).join("");
  const word = (n, c = "a") => c.repeat(n);

  assert.deepEqual(_splitText("hello world"), [["hello world", ""]]);
  assert.deepEqual(_splitText(word(MAX_CHARS)), [[word(MAX_CHARS), ""]]); // exactly 20,000 is one piece

  // blank line over line break over space
  const mixed = `${word(5000)} ${word(5000)}\n${word(5000)}\n\n${word(4000)} ${word(5000)}`;
  const pairs = _splitText(mixed);
  assert.equal(rejoin(pairs), mixed);
  assert.equal(pairs[0][1], "\n\n");
  assert.ok(pairs.every(([p]) => cp(p) <= MAX_CHARS));
  const lineBreak = `${word(8000)} ${word(8000)}\n${word(8000)}`;
  assert.deepEqual(_splitText(lineBreak).map(([, s]) => s), ["\n", ""]);
  const space = `${word(9000)}\t${word(9000)} ${word(9000)}`;
  assert.deepEqual(_splitText(space).map(([, s]) => s), [" ", ""]);

  // \r\n \r\n and tab separators are kept verbatim
  const crlf = `${word(12_000)}\r\n \r\n${word(12_000)}`;
  assert.deepEqual(_splitText(crlf), [[word(12_000), "\r\n \r\n"], [word(12_000), ""]]);
  const tabs = `${word(12_000)}\t\t${word(12_000)}`;
  assert.deepEqual(_splitText(tabs), [[word(12_000), "\t\t"], [word(12_000), ""]]);

  // a whitespace run starting exactly at the limit is a valid cut
  const atLimit = `${word(MAX_CHARS)} ${word(10)}`;
  assert.deepEqual(_splitText(atLimit), [[word(MAX_CHARS), " "], [word(10), ""]]);

  // a leading whitespace run gives an empty first piece
  const leading = ` ${word(MAX_CHARS)}`;
  const lead = _splitText(leading);
  assert.deepEqual(lead[0], ["", " "]);
  assert.equal(rejoin(lead), leading);

  // unsplittable 20,001 raises, with none of the text
  assert.throws(() => _splitText(word(20_001)), (e) => e instanceof OpamiProtectError && !e.message.includes("aaa"));
  assert.throws(() => _splitText(`ab ${word(20_001)}`), OpamiProtectError);

  // code points: no lone surrogate, same limits
  const emoji = "\u{1F600}".repeat(15_000);
  const e = _splitText(`${emoji} ${emoji}`);
  assert.equal(e.length, 2);
  assert.ok(e.every(([p, s]) => p.isWellFormed() && s.isWellFormed()));
  assert.equal(rejoin(e), `${emoji} ${emoji}`);
  assert.throws(() => _splitText("\u{1F600}".repeat(20_001)), OpamiProtectError);
});

test("a failing protect call raises before the model call", async () => {
  const client = stubClient(async () => { throw new OpamiProtectError("down"); });
  const model = fakeModel().respond(new AIMessage("never"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  await assert.rejects(ask(agent, TICKET), /down/);
  assert.equal(model.calls.length, 0);
});

test("a boundary loss raises before the model call", async () => {
  const client = stubClient(async () => ({ text: "all in one piece", placeholders: [] }));
  const model = fakeModel().respond(new AIMessage("never"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  await assert.rejects(
    agent.invoke({ messages: [new HumanMessage("Ana Silva"), new HumanMessage("Bruno Costa")] }),
    /message boundaries/,
  );
  assert.equal(model.calls.length, 0);
});

test("unknown blocks raise unless allowUnprotectedBlocks; media passes through", async () => {
  const file = { type: "file", data: "Ana Silva's contract" };
  const image = { type: "image", url: "https://example.com/id.png" };
  const mk = (opts) => {
    const { client } = mockClient();
    const model = fakeModel().respond(new AIMessage("ok"));
    return { model, agent: createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client, ...opts })] }) };
  };

  const strict = mk({});
  await assert.rejects(
    strict.agent.invoke({ messages: [new HumanMessage({ content: [{ type: "text", text: TICKET }, file] })] }),
    /"file"/,
  );
  assert.equal(strict.model.calls.length, 0);

  const media = mk({});
  await media.agent.invoke({ messages: [new HumanMessage({ content: [{ type: "text", text: TICKET }, image] })] });
  const sentMedia = JSON.stringify(media.model.calls[0].messages);
  assert.ok(sentMedia.includes("id.png") && !sentMedia.includes("Ana Silva"));

  const loose = mk({ allowUnprotectedBlocks: true });
  await loose.agent.invoke({ messages: [new HumanMessage({ content: [{ type: "text", text: TICKET }, file] })] });
  assert.equal(loose.model.calls.length, 1);
});

test("title and context of text-plain blocks are protected", async () => {
  for (const block of [
    { type: "text-plain", text: "Note body", title: "Ana Silva file" },
    { type: "text-plain", text: "Note body", extras: { context: "From ana.silva@lusomar.example" } },
    { type: "text", text: "Note body", metadata: { title: "Bruno Costa" } },
  ]) {
    const { client } = mockClient();
    const model = fakeModel().respond(new AIMessage("ok"));
    const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });
    await agent.invoke({ messages: [new HumanMessage({ content: [block] })] });
    assert.ok(noReal(sentToModel(model)), JSON.stringify(block));
  }
});

test("options such as exclude go to protect", async () => {
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("Dear [PERSON_1]"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client, exclude: ["email"] })] });

  await ask(agent, TICKET);

  assert.deepEqual(calls[0].exclude, ["email"]);
  const sent = sentToModel(model)[0];
  assert.ok(sent.includes("ana.silva@lusomar.example") && !sent.includes("Ana Silva"));
});

test("output, seed, locale, idempotencyKey, labels and text are refused", () => {
  const { client } = mockClient();
  for (const bad of [{ output: "replace" }, { seed: "x" }, { locale: "pt" }, { idempotencyKey: "k" }, { labels: {} }, { text: "x" }]) {
    assert.throws(() => opamiProtectMiddleware({ client, ...bad }), TypeError);
  }
});

test("applyToInput: false leaves human messages alone", async () => {
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("ok"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client, applyToInput: false })] });
  await ask(agent, TICKET);
  assert.equal(calls.length, 0);
});

test("responseFormat: structuredResponse and tool-call args hold the real details", async () => {
  const { client } = mockClient();
  const schema = z.object({ customer: z.string(), email: z.string() }).meta({ title: "extract" });
  const model = fakeModel().respondWithTools([
    { name: "extract", args: { customer: "[PERSON_1]", email: "[EMAIL_1]" }, id: "s1" },
  ]);
  const agent = createAgent({
    model,
    tools: [],
    responseFormat: schema,
    middleware: [opamiProtectMiddleware({ client })],
  });

  const result = await ask(agent, TICKET);

  assert.deepEqual(result.structuredResponse, { customer: "Ana Silva", email: "ana.silva@lusomar.example" });
  const calls = result.messages.flatMap((m) => m.tool_calls ?? []);
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].args, { customer: "Ana Silva", email: "ana.silva@lusomar.example" });
  assert.ok(!JSON.stringify(result.structuredResponse).includes("["));
  assert.ok(!JSON.stringify(calls).includes("[PERSON_"));
});

test("L1 the same person keeps her label when she appears again in batch 3", async () => {
  const { client } = mockClient();
  const filler = "x".repeat(11_000);
  const model = fakeModel().respond(new AIMessage("[PERSON_1], [PERSON_2] and [PERSON_3]"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });
  const result = await agent.invoke({
    messages: [new HumanMessage(`Ana Silva ${filler}`), new HumanMessage(`Bruno Costa ${filler}`), new HumanMessage(`Marta Reis ${filler} Ana Silva`)],
  });
  const sent = sentToModel(model);
  assert.ok(noReal(sent));
  assert.ok(sent[0].includes("[PERSON_3] xxx") && sent[0].includes("[PERSON_1] x"));
  assert.ok(!sent[0].includes("_r"));
  assert.equal(result.messages.at(-1).content, "Ana Silva, Bruno Costa and Marta Reis");
});

test("L2 Bruno first in batch 2, Ana keeps [PERSON_1]", async () => {
  const { client } = mockClient();
  const filler = "x".repeat(11_000);
  const model = fakeModel().respond(new AIMessage("[PERSON_1] and [PERSON_2]"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });
  const result = await agent.invoke({
    messages: [new HumanMessage(`Ana Silva ${filler}`), new HumanMessage(`Bruno Costa and Ana Silva ${filler}`)],
  });
  const sent = sentToModel(model);
  assert.ok(noReal(sent));
  assert.ok(sent[0].includes("[PERSON_2] and [PERSON_1] x"));
  assert.ok(!sent[0].includes("_r"));
  assert.equal(result.messages.at(-1).content, "Ana Silva and Bruno Costa");
});

test("batch separator: words only, old id-shaped one was overlapped, texts containing it are refused (R-63)", async () => {
  const { _batches } = await import("../src/index.js");
  const OLD = "\n[[opami-0123456789abcdef]]\n";
  const ticket = "👋 " + "a".repeat(190); // starts with a 2-unit emoji: use code-point fields
  const start = [...ticket].length;
  // The live run badged inside the old separator: 196-218 in code points.
  const stub = { codePointStart: 196, codePointEnd: 218 };
  assert.ok(stub.codePointStart < start + [...OLD].length && stub.codePointEnd > start);
  const [sep, groups] = _batches(["a", "b"]);
  assert.equal(sep, "\n§§ message break §§\n");
  assert.ok(!/[\[\]<>]/.test(sep) && !/\d/.test(sep) && !/[0-9a-f]{6}/i.test(sep) && !/opami/i.test(sep));
  assert.deepEqual(groups, [[0, 1]]);

  // refused before any protect call
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("never"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });
  await assert.rejects(ask(agent, `x${sep}y`), (e) => e.message.includes("§§ message break §§"));
  assert.equal(calls.length, 0);
  assert.equal(model.calls.length, 0);

  // round trip, and fail closed when a detection overlaps the separator
  const ok = mockClient();
  const m2 = fakeModel().respond(new AIMessage("ok"));
  const a2 = createAgent({ model: m2, tools: [], middleware: [opamiProtectMiddleware({ client: ok.client })] });
  await a2.invoke({ messages: [{ role: "user", content: "Ana Silva" }, { role: "assistant", content: "hi" }, { role: "user", content: "Bruno Costa" }] }, { configurable: { thread_id: "r" } });
  assert.equal(m2.calls.length, 1);
  const bad = stubClient(async (t) => ({ text: t.replace("message break", "[ID_1]"), placeholders: [] }));
  const m3 = fakeModel().respond(new AIMessage("never"));
  const a3 = createAgent({ model: m3, tools: [], middleware: [opamiProtectMiddleware({ client: bad })] });
  await assert.rejects(a3.invoke({ messages: [{ role: "user", content: "a" }, { role: "assistant", content: "b" }] }, { configurable: { thread_id: "b" } }), /message boundaries/);
  assert.equal(m3.calls.length, 0);
});

// A copy of the Python twin's list (langchain-opami, REFUSED_OPTIONS in middleware.py), in snake_case, in
// test/data/python-refused-options.json. To refresh it, copy the keys of that dict after changing it there.
// The twin's tests compare their list with a copy of ours.
test("the refused options match the copy of the Python twin list", () => {
  const python = JSON.parse(readFileSync(new URL("./data/python-refused-options.json", import.meta.url), "utf-8"));
  const camel = (n) => n.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
  assert.deepEqual([...python.map(camel)].sort(), [..._REFUSED_OPTIONS].sort());
});
