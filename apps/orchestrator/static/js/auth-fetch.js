/* auth-fetch.js — include before any other script that calls fetch() */
// ---- auth-fetch shim: attach `Authorization: Bearer <token>` to same-origin API calls ----
// Same snippet lives in auth-fetch.js; include that file in your base template and
// delete these copies when convenient. The guard makes double-loading harmless.
(function installAuthFetch() {
  if (window.__qpAuthFetch) return;
  window.__qpAuthFetch = true;
  const nativeFetch = window.fetch.bind(window);
  window.fetch = async (input, init = {}) => {
    const rawUrl = typeof input === "string" ? input : input.url;
    let sameOrigin = false;
    try {
      sameOrigin = new URL(rawUrl, location.href).origin === location.origin;
    } catch {
      /* treat as cross-origin */
    }
    const isAuthEndpoint = /\/api\/auth\/(login|signup)(\?|$)/.test(rawUrl);

    if (sameOrigin && !isAuthEndpoint) {
      const token = localStorage.getItem("qp_token");
      if (token) {
        const headers = new Headers(
          init.headers || (input instanceof Request ? input.headers : undefined),
        );
        if (!headers.has("Authorization"))
          headers.set("Authorization", `Bearer ${token}`);
        init = { ...init, headers };
      }
    }

    const res = await nativeFetch(input, init);
    if (res.status === 401 && sameOrigin && !isAuthEndpoint) {
      localStorage.removeItem("qp_token");
      localStorage.removeItem("qp_user_id");
      localStorage.removeItem("qp_session_id");
      if (!location.pathname.startsWith("/login")) location.href = "/login";
    }
    return res;
  };
})();
