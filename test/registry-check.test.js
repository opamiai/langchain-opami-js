// Logic of scripts/registry-check.mjs against the mocked Opami client. No network, no keys.
import { test, mock } from "node:test";
import assert from "node:assert/strict";
import { OpamiProtect } from "opami-protect";
import { check, main, TICKET } from "../scripts/registry-check.mjs";
import { mockClient } from "./helpers.js";

// The mocked API of helpers.js knows Ana Silva and the email; it also finds the other names.
const quiet = () => {
  const lines = [];
  const log = mock.method(console, "log", (...a) => lines.push(a.join(" ")));
  return { lines, restore: () => log.mock.restore() };
};

// A client whose API detects nothing: the stand-in then sees the real text.
const blindClient = () => {
  const fetch = async (_url, init) => {
    const { text, model, labels } = JSON.parse(init.body);
    const body = { request_id: "r", model, detections: [], usage: { characters: text.length, cost_eur: "0" }, placeholder_text: text, placeholders: [] };
    if (labels) body.labels = { language: "en", entries: labels.entries ?? [] };
    return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
  };
  return new OpamiProtect({ apiKey: "opk_test_key", fetch, maxRetries: 0 });
};

test("a good restore passes", async () => {
  assert.equal(await check({ client: mockClient().client }), null);
});

test("main prints PASS and the version, exit 0", async () => {
  const out = quiet();
  try {
    assert.equal(await main({}, { client: mockClient().client }), 0);
  } finally {
    out.restore();
  }
  assert.equal(out.lines[0], "PASS");
  assert.match(out.lines[1], /^langchain-opami \d+\.\d+\.\d+/);
});

test("FAIL when the stand-in sees the name", async () => {
  assert.match(await check({ client: blindClient() }), /saw the name/);
  const out = quiet();
  try {
    assert.equal(await main({}, { client: blindClient() }), 1);
  } finally {
    out.restore();
  }
  assert.match(out.lines[0], /^FAIL: /);
});

test("stdout never contains the ticket text, the key or a name", async () => {
  const out = quiet();
  try {
    await main({ OPAMI_API_KEY: "opk_secret" }, { client: mockClient().client });
    await main({}, { client: blindClient() });
  } finally {
    out.restore();
  }
  const all = out.lines.join("\n");
  for (const secret of [TICKET, "Ana Silva", "ana.silva@lusomar.example", "Bruno Costa", "opk_secret"]) {
    assert.ok(!all.includes(secret), `stdout leaked ${secret.slice(0, 6)}`);
  }
});

test("a missing key exits 2 without a client", async () => {
  const out = quiet();
  try {
    assert.equal(await main({}), 2);
  } finally {
    out.restore();
  }
  assert.ok(!out.lines.join("\n").includes("Ana"));
});
