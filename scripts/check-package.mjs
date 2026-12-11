// Release gate: the packed files are exactly package.json, README.md, LICENSE and files under src/,
// and this version of the package is not on the npm registry yet.
//
//   npm run check:package
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const npm = process.platform === "win32" ? "npm.cmd" : "npm";

/** The files that are not allowed in the package, as a list of paths. */
export function unexpectedFiles(paths) {
  const allowed = new Set(["package.json", "README.md", "LICENSE"]);
  return paths.filter((p) => !allowed.has(p) && !p.startsWith("src/"));
}

/** The required files that are missing from the package. */
export function missingFiles(paths) {
  return ["package.json", "README.md", "LICENSE"].filter((p) => !paths.includes(p));
}

function packedPaths() {
  const out = execFileSync(npm, ["pack", "--dry-run", "--json"], { cwd: ROOT, encoding: "utf-8", stdio: ["ignore", "pipe", "ignore"] });
  return JSON.parse(out)[0].files.map((f) => f.path.replaceAll("\\", "/"));
}

/** true when the registry already has name@version. An E404 means not yet published. */
function alreadyPublished(name, version) {
  try {
    const out = execFileSync(npm, ["view", `${name}@${version}`, "version"], { cwd: ROOT, encoding: "utf-8", stdio: ["ignore", "pipe", "pipe"] });
    return out.trim() === version;
  } catch (error) {
    const text = `${error.stderr ?? ""}${error.stdout ?? ""}`;
    if (/E404|404 Not Found/.test(text)) return false;
    throw new Error(`npm view failed, so the registry check could not be done:\n${text.trim()}`);
  }
}

export function main() {
  const { name, version } = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf-8"));
  const paths = packedPaths();
  const bad = unexpectedFiles(paths);
  const missing = missingFiles(paths);
  if (bad.length) {
    console.error(`check:package FAILED: unexpected files in the package: ${bad.join(", ")}`);
    return 1;
  }
  if (missing.length) {
    console.error(`check:package FAILED: missing from the package: ${missing.join(", ")}`);
    return 1;
  }
  if (alreadyPublished(name, version)) {
    console.error(`check:package FAILED: ${name}@${version} is already on the npm registry. Bump the version.`);
    return 1;
  }
  console.log(`check:package ok: ${paths.length} files, ${name}@${version} not yet published.`);
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
