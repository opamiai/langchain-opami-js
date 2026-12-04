// Manual check: the batch separator comes back unchanged from the live Opami Protect API (R-63).
//
// Run it with a real key, before a release. It costs 20 detect calls and is not part of the tests:
//
//   OPAMI_API_KEY=... node scripts/live-separator-check.mjs [--record]
//
// It never prints the key, the response text or any detected text.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { OpamiProtect } from "opami-protect";
import { _batches } from "../src/index.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const README = join(HERE, "..", "README.md");
const PACKAGE_JSON = join(HERE, "..", "package.json");

export const TOOL_TEXTS = JSON.parse(readFileSync(join(HERE, "tool_texts.json"), "utf-8"));

// The SB-3 ticket, exactly.
export const TICKET =
  "👋 Ana Silva from Lusomar says her tax number 123 456 789 is wrong on " +
  "invoice 2041. She wrote from ana.silva@lusomar.example and wants " +
  "Bruno Costa to call her. Ana also asked Marta Reis to join.";

const START_MARK = "<!-- r63-live-check -->";
const END_MARK = "<!-- /r63-live-check -->";

const language = (i) => (i < 10 ? "en" : "pt");
const cpLength = (s) => [...s].length;

/**
 * null when the sample passes, else the reason it failed. `sepStart` is the
 * separator's offset in code points. Detection offsets must be code points
 * (`codePointStart`/`codePointEnd`): `start`/`end` are UTF-16 indexes in the JS SDK.
 */
export function checkSample(result, separator, sepStart) {
  const sepEnd = sepStart + cpLength(separator);
  if (result.placeholderText.split(separator).length !== 2) return "separator changed in placeholderText";
  for (const d of result.detections) {
    if (d.codePointStart < sepEnd && d.codePointEnd > sepStart) {
      return `${d.type} overlaps the separator (start ${d.codePointStart}, end ${d.codePointEnd})`;
    }
  }
  return null;
}

function refusal(env) {
  if (!env.OPAMI_API_KEY) return "OPAMI_API_KEY is not set. Set it to a real key and run again.";
  if ("OPAMI_BASE_URL" in env) {
    return "OPAMI_BASE_URL is set. This check only means something against the live API: unset it and run again.";
  }
  if (env.CI) return "This is a manual check and must not run in CI (R-27).";
  return null;
}

function record(line) {
  const text = readFileSync(README, "utf-8");
  const start = text.indexOf(START_MARK);
  const end = start === -1 ? -1 : text.indexOf(END_MARK, start);
  if (end === -1) {
    console.log(`README.md has no ${START_MARK} block; nothing recorded.`);
    return;
  }
  writeFileSync(README, `${text.slice(0, start)}${START_MARK}\n${line}\n${text.slice(end)}`, "utf-8");
  console.log("Recorded in README.md.");
}

// The installed SDK's version: walk up from its entry point to its package.json.
function sdkVersion() {
  let dir = dirname(fileURLToPath(import.meta.resolve("opami-protect")));
  for (;;) {
    const file = join(dir, "package.json");
    if (existsSync(file)) {
      const pkg = JSON.parse(readFileSync(file, "utf-8"));
      if (pkg.name === "opami-protect") return pkg.version;
    }
    const parent = dirname(dir);
    if (parent === dir) return "unknown";
    dir = parent;
  }
}

export async function main(argv = process.argv.slice(2), env = process.env) {
  const message = refusal(env);
  if (message) {
    console.log(message);
    return 2;
  }
  const packageVersion = JSON.parse(readFileSync(PACKAGE_JSON, "utf-8")).version;
  const client = new OpamiProtect({ apiKey: env.OPAMI_API_KEY });
  const sepStart = cpLength(TICKET);
  let passed = 0;
  for (let i = 0; i < TOOL_TEXTS.length; i++) {
    const toolText = TOOL_TEXTS[i];
    const [separator] = _batches([TICKET, toolText]);
    let result;
    try {
      result = await client.detect({ text: TICKET + separator + toolText, output: "placeholders" });
    } catch (error) {
      console.log(`#${String(i).padStart(2, "0")} ${language(i)} ERROR ${error?.constructor?.name ?? "Error"} at sample ${i}`);
      return 1;
    }
    const reason = checkSample(result, separator, sepStart);
    const tag = `#${String(i).padStart(2, "0")} ${language(i)}`;
    if (reason === null) {
      passed++;
      console.log(`${tag} PASS`);
    } else {
      console.log(`${tag} FAIL ${reason}`);
    }
  }
  const today = new Date().toISOString().slice(0, 10);
  const sdk = sdkVersion();
  console.log(
    `R-63 live separator check: ${passed}/${TOOL_TEXTS.length} passed, ${today}, ` +
      `opami-protect ${sdk}, langchain-opami ${packageVersion}`,
  );
  if (passed !== TOOL_TEXTS.length) return 1;
  if (argv.includes("--record")) {
    record(
      `- Batch separator checked against the live API on ${today}: 20/20 samples came back ` +
        `unchanged (opami-protect ${sdk}, langchain-opami ${packageVersion}).`,
    );
  }
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = await main();
}
