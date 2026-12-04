// Logic of scripts/live-separator-check.mjs against stubs. No network.
import { test, mock } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { checkSample, main, TICKET, TOOL_TEXTS } from "../scripts/live-separator-check.mjs";

const TOOL_TEXTS_SHA256 = "270de43d74ed503d51b167adce7bc2e4f273640700665dab1c73b2e94a738e73";

// The SB-3 ticket: three source lines, joined with no newline.
const SB3_TICKET =
  "👋 Ana Silva from Lusomar says her tax number 123 456 789 is wrong on " +
  "invoice 2041. She wrote from ana.silva@lusomar.example and wants " +
  "Bruno Costa to call her. Ana also asked Marta Reis to join.";

const SEP = "\n[[opami-0123456789abcdef]]\n";
const SEP_START = [...TICKET].length;
const SEP_LEN = [...SEP].length;

// A detection with both offset kinds; `u` is the extra UTF-16 unit the 👋 adds.
const det = (type, cpStart, cpEnd, u = 1) => ({
  type,
  start: cpStart + u,
  end: cpEnd + u,
  codePointStart: cpStart,
  codePointEnd: cpEnd,
});
const result = (placeholderText, ...detections) => ({ placeholderText, detections });

// (a)
test("separator kept without overlap passes", () => {
  assert.equal(checkSample(result(`[PERSON_1] ticket${SEP}tool text`, det("person", 3, 12)), SEP, SEP_START), null);
});

// (b)
test("a detection overlapping the separator fails", () => {
  const reason = checkSample(result(`x${SEP}y`, det("email", SEP_START + 5, SEP_START + 20)), SEP, SEP_START);
  assert.ok(reason);
  assert.match(reason, /email/);
  assert.ok(reason.includes(String(SEP_START + 5)));
});

// (c)
test("a detection touching the separator edge passes", () => {
  const edge = result(`x${SEP}y`, det("person", 0, SEP_START), det("id", SEP_START + SEP_LEN, 9999));
  assert.equal(checkSample(edge, SEP, SEP_START), null);
});

// (d)
test("an altered separator fails", () => {
  assert.ok(checkSample(result(`x${SEP.replace("opami", "[ID_1]")}y`), SEP, SEP_START));
});

// (e)
test("main refuses when OPAMI_BASE_URL is set, without printing the key", async () => {
  const log = mock.method(console, "log", () => {});
  try {
    const code = await main([], { OPAMI_API_KEY: "key-for-test", OPAMI_BASE_URL: "http://localhost:1" });
    assert.equal(code, 2);
    assert.ok(!log.mock.calls.some((c) => c.arguments.join(" ").includes("key-for-test")));
  } finally {
    log.mock.restore();
  }
});

// (f)
test("main refuses without a key or in CI", async () => {
  const log = mock.method(console, "log", () => {});
  try {
    assert.equal(await main([], { OPAMI_API_KEY: "" }), 2);
    assert.equal(await main([], {}), 2);
    assert.equal(await main([], { OPAMI_API_KEY: "key-for-test", CI: "true" }), 2);
  } finally {
    log.mock.restore();
  }
});

// (g)
test("tool texts: counts, lengths, shape and the shared file", () => {
  assert.equal(TOOL_TEXTS.length, 20);
  for (const t of TOOL_TEXTS) {
    const n = [...t].length;
    assert.ok(n >= 1500 && n <= 4000, `length ${n}`);
  }
  assert.ok(TOOL_TEXTS.filter((t) => "{[".includes(t.trimStart()[0])).length >= 4);
  assert.ok(TOOL_TEXTS.filter((t) => t.includes("[[") || t.includes("<<<")).length >= 4);
  const data = readFileSync(new URL("../scripts/tool_texts.json", import.meta.url));
  assert.equal(createHash("sha256").update(data).digest("hex"), TOOL_TEXTS_SHA256);
});

// (g)
test("the ticket is the SB-3 ticket", () => {
  assert.equal(TICKET, SB3_TICKET);
  assert.ok(TICKET.startsWith("👋 "));
});

// (h)
test("checkSample uses code-point offsets, not UTF-16 start/end", () => {
  // Code points overlap the separator, UTF-16 offsets (one unit later) do not.
  const cpOverlap = { type: "id", codePointStart: SEP_START + SEP_LEN - 1, codePointEnd: SEP_START + SEP_LEN + 5, start: SEP_START + SEP_LEN + 1, end: SEP_START + SEP_LEN + 6 };
  assert.ok(checkSample(result(`x${SEP}y`, cpOverlap), SEP, SEP_START));
  // UTF-16 offsets overlap the separator, code points touch its end only.
  const u16Overlap = { type: "id", codePointStart: SEP_START + SEP_LEN, codePointEnd: SEP_START + SEP_LEN + 5, start: SEP_START + SEP_LEN - 1, end: SEP_START + SEP_LEN + 5 };
  assert.equal(checkSample(result(`x${SEP}y`, u16Overlap), SEP, SEP_START), null);
});
