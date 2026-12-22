// CPU 여러 코어를 쓰려면 페이지가 '교차 출처 격리' 상태여야 하는데 GitHub Pages 는 그 헤더를 못 붙인다.
// 그래서 서비스 워커가 같은 사이트 응답에 헤더만 덧붙인다. 다른 일은 하지 않는다.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  if (new URL(e.request.url).origin !== self.location.origin) return;
  e.respondWith(fetch(e.request).then((r) => {
    if (r.status === 0 || r.status === 304) return r;
    const h = new Headers(r.headers);
    h.set("Cross-Origin-Opener-Policy", "same-origin");
    h.set("Cross-Origin-Embedder-Policy", "require-corp");
    return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
  }));
});
