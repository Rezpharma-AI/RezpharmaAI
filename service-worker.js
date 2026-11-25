const CACHE_NAME = "rezpharma-v1";
const SHELL = [
  "/",
  "/index.html",
  "/dashboard.html",
  "/login.html",
  "/manifest.json",
  "/icon-192.png",
  "/icon-512.png"
];

// Install: precache app shell
self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(SHELL)).then(() => self.skipWaiting())
  );
});

// Activate: clear old caches
self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

// Fetch: cache-first for shell, network-only for API
self.addEventListener("fetch", event => {
  const url = new URL(event.request.url);

  // Never cache API calls — always live
  if (url.hostname.includes("api.rezpharmacdss.me")) {
    return; // let browser handle it
  }

  // Cache-first for the shell
  event.respondWith(
    caches.match(event.request).then(cached => cached || fetch(event.request))
  );
});