"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SRC = fs.readFileSync(path.join(__dirname, "../../apps/orchestrator/sw.js"), "utf8");

function load({ cached = {}, network }) {
  const handlers = {};
  const store = { "stresscheck-v1": {}, "stresscheck-v2": { ...cached }, "stresscheck-models-v1": {}, "stresscheck-wasm-v1": {} };
  const deleted = [];
  const cacheApi = (name) => ({
    match: async (req) => store[name][req.url || req],
    put: async (req, res) => { store[name][req.url || req] = res; },
    addAll: async () => {},
  });
  const caches = {
    open: async (n) => cacheApi(n),
    keys: async () => Object.keys(store),
    delete: async (n) => { deleted.push(n); delete store[n]; return true; },
    match: async (req) => { for (const n of Object.keys(store)) if (store[n][req.url || req]) return store[n][req.url || req]; },
  };
  const sandbox = {
    self: { addEventListener: (t, fn) => (handlers[t] = fn), skipWaiting() {} },
    caches, clients: { claim: async () => {} }, console, URL,
    fetch: async (req) => network(req),
  };
  vm.runInNewContext(SRC, sandbox);
  return { handlers, store, deleted };
}

const fetchEvent = (url, mode = "no-cors") => {
  let promise;
  return { request: { url, mode }, respondWith: (p) => (promise = p), get result() { return promise; } };
};

test("activating purges caches from older versions", async () => {
  const h = load({ network: async () => ({ ok: true }) });
  let done;
  h.handlers.activate({ waitUntil: (p) => (done = p) });
  await done;
  assert.deepEqual(h.deleted, ["stresscheck-v1"]);
});

test("app JS is fetched network-first, so a new release is never masked by the cache", async () => {
  const fresh = { ok: true, tag: "fresh", clone() { return this; } };
  const h = load({ cached: { "http://x/static/js/app.js": { ok: true, tag: "stale" } }, network: async () => fresh });
  const ev = fetchEvent("http://x/static/js/app.js");
  h.handlers.fetch(ev);
  assert.equal((await ev.result).tag, "fresh");
});

test("app JS falls back to the cache when offline", async () => {
  const h = load({ cached: { "http://x/static/js/app.js": { ok: true, tag: "stale" } }, network: async () => { throw new Error("offline"); } });
  const ev = fetchEvent("http://x/static/js/app.js");
  h.handlers.fetch(ev);
  assert.equal((await ev.result).tag, "stale");
});

test("the ONNX model stays cache-first and API calls are never intercepted", async () => {
  const h = load({ cached: { "http://x/static/models/tcn_audio_model.onnx": { ok: true, tag: "model" } }, network: async () => { throw new Error("should not hit network"); } });
  const model = fetchEvent("http://x/static/models/tcn_audio_model.onnx");
  h.handlers.fetch(model);
  assert.equal((await model.result).tag, "model");
  const api = fetchEvent("http://x/api/files");
  h.handlers.fetch(api);
  assert.equal(api.result, undefined);
});
