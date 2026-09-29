const CACHE_NAME = "stresscheck-v2"; // bump when caching rules change: old entries are purged on activate
const MODEL_CACHE = "stresscheck-models-v1";

const STATIC_ASSETS = [
  "/companion",
  "/static/css/styles.css",
  "/static/js/ort.min.js",
  "/static/js/tcn-stress-detector.js",
  "/static/js/tcn-worker.js",
  "/static/js/audio-worklet.js",
  "/static/manifest.json",
];
const MODEL_ASSETS = ["/static/models/tcn_audio_model.onnx"];

self.addEventListener("install", (e) => {
  self.skipWaiting();
  e.waitUntil(
    Promise.all([
      caches.open(CACHE_NAME).then((c) => c.addAll(STATIC_ASSETS)),
      caches.open(MODEL_CACHE).then((c) => c.addAll(MODEL_ASSETS)),
    ]).catch((err) => console.error("[SW] Install failed:", err)),
  );
});

self.addEventListener("activate", (e) => {
  const keep = [CACHE_NAME, MODEL_CACHE, "stresscheck-wasm-v1"];
  e.waitUntil(
    caches
      .keys()
      // Drop caches from older versions: v1 held cache-first copies of app.js etc.
      .then((names) =>
        Promise.all(names.filter((n) => !keep.includes(n)).map((n) => caches.delete(n))),
      )
      .then(() => clients.claim()),
  );
});

// App code changes with releases, so it is fetched network-first (the cache is only an
// offline fallback). Big, immutable files (ONNX runtime, model) stay cache-first.
function isAppCode(url) {
  return (
    url.pathname.startsWith("/static/") &&
    /\.(js|css|json)$/.test(url.pathname) &&
    !/\/ort[^/]*$/.test(url.pathname)
  );
}

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);

  // Bypass Service Worker  MJS files — let browser handle them directly
  if (url.pathname.endsWith(".mjs")) {
    return; // Don't call e.respondWith — let browser fetch normally
  }
  // Never cache or intercept API calls: responses are per-user and auth-gated
  if (url.pathname.startsWith("/api/")) return;
  if (url.pathname.endsWith(".wasm")) {
    e.respondWith(
      caches.open("stresscheck-wasm-v1").then((cache) =>
        cache.match(e.request).then((cached) => {
          if (cached) {
            console.log("[SW] WASM served from pre-cache:", url.pathname);
            return cached;
          }
          // First visit or cache miss — network fetch (normal browser behavior)
          console.log("[SW] WASM not in cache yet, fetching from network");
          return fetch(e.request);
        }),
      ),
    );
    return;
  }
  if (url.pathname === "/companion") {
    e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
    return;
  }

  if (isAppCode(url)) {
    e.respondWith(
      fetch(e.request)
        .then((response) => {
          if (response.ok) {
            const copy = response.clone();
            caches.open(CACHE_NAME).then((c) => c.put(e.request, copy));
          }
          return response;
        })
        .catch(() => caches.match(e.request, { ignoreSearch: true })),
    );
    return;
  }

  e.respondWith(
    caches.match(e.request).then((cached) => {
      if (cached) return cached;
      return fetch(e.request)
        .then((response) => {
          if (
            response.ok &&
            (url.pathname.startsWith("/static/") ||
              url.pathname.startsWith("/companion"))
          ) {
            const cacheName = url.pathname.includes(".onnx")
              ? MODEL_CACHE
              : CACHE_NAME;
            caches
              .open(cacheName)
              .then((c) => c.put(e.request, response.clone()));
          }
          return response;
        })
        .catch(() => {
          if (e.request.mode === "navigate") return caches.match("/companion");
        });
    }),
  );
});
