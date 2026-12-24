// Guards .github/workflows/publish.yml: npm trusted publishing (OIDC), no npm token. Text checks only, no network.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const RAW = readFileSync(fileURLToPath(new URL("../.github/workflows/publish.yml", import.meta.url)), "utf8");

test("publish.yml uses no secrets", () => {
  assert.doesNotMatch(RAW, /\bsecrets\./);
});

test("publish.yml does not set NODE_AUTH_TOKEN", () => {
  assert.doesNotMatch(RAW, /NODE_AUTH_TOKEN/);
});

test("publish.yml grants id-token: write for OIDC", () => {
  assert.match(RAW, /^\s*id-token:\s*write\s*(#.*)?$/m);
});

test("publish.yml pins Node to exactly 24.24.0", () => {
  assert.match(RAW, /^\s*node-version:\s*24\.24\.0\s*(#.*)?$/m);
  assert.equal(RAW.match(/node-version:/g).length, 1);
});
