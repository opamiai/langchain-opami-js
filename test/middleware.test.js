import assert from "node:assert/strict";
import test from "node:test";
import { HumanMessage } from "@langchain/core/messages";
import { tool } from "langchain";
import { z } from "zod";
import { AIMessage, MemorySaver, REAL, TICKET, ask, createAgent, fakeModel, mockClient, opamiProtectMiddleware, sentToModel } from "./helpers.js";
import { MAX_CHARS, OpamiProtectError } from "../src/index.js";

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
  const model = fakeModel().respond(new AIMessage("[PERSON_1], [PERSON_1_r2] and [PERSON_1_r3]"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });
  const message = (name) => new HumanMessage(`${name} ${filler}`);

  const result = await agent.invoke({ messages: [message("Ana Silva"), message("Bruno Costa"), message("Marta Reis")] });

  assert.equal(calls.length, 3);
  for (const c of calls) assert.ok(c.text.length <= MAX_CHARS);
  const sent = sentToModel(model);
  assert.ok(noReal(sent));
  assert.ok(sent[0].includes("[PERSON_1_r2]") && sent[0].includes("[PERSON_1_r3]"));
  assert.equal(result.messages.at(-1).content, "Ana Silva, Bruno Costa and Marta Reis");
});

test("a single text over 20,000 characters raises before the model is called", async () => {
  const { client, calls } = mockClient();
  const model = fakeModel().respond(new AIMessage("never"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  await assert.rejects(ask(agent, "Ana Silva " + "x".repeat(MAX_CHARS)), /20000 characters/);
  assert.equal(calls.length, 0);
  assert.equal(model.calls.length, 0);
});

test("a failing protect call raises before the model call", async () => {
  const client = { protect: async () => { throw new OpamiProtectError("down"); } };
  const model = fakeModel().respond(new AIMessage("never"));
  const agent = createAgent({ model, tools: [], middleware: [opamiProtectMiddleware({ client })] });

  await assert.rejects(ask(agent, TICKET), /down/);
  assert.equal(model.calls.length, 0);
});

test("a boundary loss raises before the model call", async () => {
  const client = { protect: async () => ({ text: "all in one piece", placeholders: [] }) };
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

test("output, seed, locale and idempotencyKey are refused", () => {
  const { client } = mockClient();
  for (const bad of [{ output: "replace" }, { seed: "x" }, { locale: "pt" }, { idempotencyKey: "k" }]) {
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
