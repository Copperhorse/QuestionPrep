// Run with: node --test tests/js   (also invoked by tests/test_js.py)
// status-panel.js is a browser IIFE, so it is executed in a vm with just enough of a DOM.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SRC = fs.readFileSync(
  path.join(__dirname, "../../apps/orchestrator/static/js/status-panel.js"),
  "utf8",
);

// An element that accepts any property read, call or assignment.
function fakeEl() {
  const store = { style: {}, dataset: {}, children: [], classList: { add() {}, remove() {}, toggle() {}, contains: () => false } };
  return new Proxy(function () {}, {
    get(_t, prop) {
      if (prop in store) return store[prop];
      if (prop === Symbol.toPrimitive) return () => "";
      if (typeof prop === "symbol") return undefined;
      return () => fakeEl();
    },
    set(_t, prop, value) {
      store[prop] = value;
      return true;
    },
  });
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

function load({ token = "tok", ticketResponses } = {}) {
  const sources = [];
  const fetchCalls = [];
  const timers = [];
  const responses = [...(ticketResponses || [])];

  class FakeEventSource {
    constructor(url) {
      this.url = url;
      this.closed = false;
      sources.push(this);
    }
    close() {
      this.closed = true;
    }
  }

  const sandbox = {
    console,
    document: {
      createElement: () => fakeEl(),
      getElementById: () => fakeEl(),
      createRange: () => fakeEl(),
      head: { appendChild() {} },
      body: { appendChild() {} },
    },
    localStorage: { getItem: (k) => (k === "qp_token" ? token : null) },
    EventSource: FakeEventSource,
    setTimeout: (fn, ms) => timers.push({ fn, ms }) && timers.length,
    setInterval: () => 0,
    clearTimeout() {},
    fetch: async (url, opts = {}) => {
      fetchCalls.push({ url, opts });
      if (url === "/api/events/ticket") {
        const next = responses.length ? responses.shift() : { ok: true, ticket: `T${fetchCalls.filter((c) => c.url === url).length}` };
        if (next instanceof Error) throw next;
        return { ok: next.ok, status: next.status || (next.ok ? 200 : 401), json: async () => ({ ticket: next.ticket }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  };
  sandbox.window = sandbox;
  vm.runInNewContext(SRC, sandbox);
  return { sources, fetchCalls, timers };
}

const ticketCalls = (h) => h.fetchCalls.filter((c) => c.url === "/api/events/ticket");

test("connects with a freshly fetched ticket, never the bare URL", async () => {
  const h = load();
  await flush();
  assert.equal(ticketCalls(h).length, 1);
  assert.equal(ticketCalls(h)[0].opts.method, "POST");
  assert.equal(ticketCalls(h)[0].opts.headers.Authorization, "Bearer tok");
  assert.deepEqual(h.sources.map((s) => s.url), ["/api/events?ticket=T1"]);
});

test("every reconnect fetches a new ticket (tickets are single-use)", async () => {
  const h = load();
  await flush();
  h.sources[0].onerror(); // connection dropped
  assert.equal(h.sources[0].closed, true);
  const retry = h.timers.find((t) => t.ms === 3000);
  assert.ok(retry, "a reconnect is scheduled");
  retry.fn();
  await flush();
  assert.equal(ticketCalls(h).length, 2);
  assert.deepEqual(h.sources.map((s) => s.url), ["/api/events?ticket=T1", "/api/events?ticket=T2"]);

  h.sources[1].onerror();
  h.timers.filter((t) => t.ms === 3000).at(-1).fn();
  await flush();
  assert.equal(h.sources[2].url, "/api/events?ticket=T3");
});

test("an expired session (401 on the ticket) does not open a stream and keeps retrying", async () => {
  const h = load({ ticketResponses: [{ ok: false, status: 401 }] });
  await flush();
  assert.equal(h.sources.length, 0);
  const retry = h.timers.find((t) => t.ms === 3000);
  assert.ok(retry);
  retry.fn();
  await flush();
  assert.deepEqual(h.sources.map((s) => s.url), ["/api/events?ticket=T2"]);
});

test("a network error while fetching the ticket is retried", async () => {
  const h = load({ ticketResponses: [new Error("offline")] });
  await flush();
  assert.equal(h.sources.length, 0);
  h.timers.find((t) => t.ms === 3000).fn();
  await flush();
  assert.equal(h.sources.length, 1);
});

test("the ticket is URL-encoded", async () => {
  const h = load({ ticketResponses: [{ ok: true, ticket: "a b&c=d" }] });
  await flush();
  assert.equal(h.sources[0].url, "/api/events?ticket=a%20b%26c%3Dd");
});

test("without a stored token no Authorization header is sent", async () => {
  const h = load({ token: null });
  await flush();
  assert.equal(JSON.stringify(ticketCalls(h)[0].opts.headers), "{}");  // (objects from the vm realm)
});

test("status polling sends the token too", async () => {
  const h = load();
  await flush();
  const status = h.fetchCalls.find((c) => c.url === "/api/status");
  assert.equal(status.opts.headers.Authorization, "Bearer tok");
});
