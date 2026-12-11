// Registry check: the README example, with a stand-in chat model that answers with the text it
// received (no OpenAI key needed), against the live Opami Protect API. A few detect calls.
//
//   OPAMI_API_KEY=... node registry-check.mjs
//
// It prints only PASS or FAIL: <which assertion>, and the package version. Never the key or the text.
// Exit 0 = PASS, 1 = FAIL, 2 = OPAMI_API_KEY is not set.
import { readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createAgent } from "langchain";
import { AIMessage } from "@langchain/core/messages";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { opamiProtectMiddleware } from "langchain-opami";

// The SB-3 ticket, exactly as in scripts/live-separator-check.mjs.
export const TICKET =
  "👋 Ana Silva from Lusomar says her tax number 123 456 789 is wrong on " +
  "invoice 2041. She wrote from ana.silva@lusomar.example and wants " +
  "Bruno Costa to call her. Ana also asked Marta Reis to join.";

const NAME = "Ana Silva";
const EMAIL = "ana.silva@lusomar.example";

const textOf = (content) =>
  typeof content === "string" ? content : content.map((b) => (typeof b === "string" ? b : (b.text ?? ""))).join("");

/** A chat model that answers with the text of the last message it received, and keeps what it saw. */
class StandInModel extends BaseChatModel {
  constructor() {
    super({});
    this.seen = [];
  }
  _llmType() {
    return "stand-in";
  }
  bindTools() {
    return this;
  }
  async _generate(messages) {
    this.seen.push(messages.map((m) => textOf(m.content)).join("\n"));
    const answer = textOf(messages.at(-1).content);
    return { generations: [{ text: answer, message: new AIMessage(answer) }] };
  }
}

/** The installed langchain-opami's version: walk up from its entry point to its package.json. */
export function installedVersion() {
  let dir = dirname(fileURLToPath(import.meta.resolve("langchain-opami")));
  for (;;) {
    const file = join(dir, "package.json");
    if (existsSync(file)) {
      const pkg = JSON.parse(readFileSync(file, "utf-8"));
      if (pkg.name === "langchain-opami") return pkg.version;
    }
    const parent = dirname(dir);
    if (parent === dir) return "unknown";
    dir = parent;
  }
}

/** null when every assertion holds, else the name of the first one that failed. `client` is optional (tests). */
export async function check({ client } = {}) {
  const model = new StandInModel();
  const agent = createAgent({
    model,
    tools: [],
    middleware: [opamiProtectMiddleware(client ? { client } : {})],
  });
  let result;
  try {
    result = await agent.invoke({ messages: [{ role: "user", content: TICKET }] });
  } catch (error) {
    return `the agent call raised ${error?.constructor?.name ?? "Error"}`;
  }
  const seen = model.seen.join("\n");
  if (seen.includes(NAME)) return "the model saw the name";
  if (seen.includes(EMAIL)) return "the model saw the email address";
  if (!seen.includes("[PERSON_")) return "the model saw no [PERSON_ placeholder";
  const answer = textOf(result.messages.at(-1).content);
  if (!answer.includes(NAME)) return "the answer is missing the name";
  if (!answer.includes(EMAIL)) return "the answer is missing the email address";
  return null;
}

export async function main(env = process.env, options = {}) {
  if (!env.OPAMI_API_KEY && !options.client) {
    console.log("OPAMI_API_KEY is not set. Set it to a real key and run again.");
    return 2;
  }
  const failure = await check(options);
  console.log(failure === null ? "PASS" : `FAIL: ${failure}`);
  console.log(`langchain-opami ${installedVersion()}`);
  return failure === null ? 0 : 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = await main();
}
