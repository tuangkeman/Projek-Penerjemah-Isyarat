// Service worker: aplikasi tetap bisa dibuka offline setelah kunjungan pertama.
// Strategi: ambil dari jaringan dulu (agar pembaruan kode langsung terpakai), cache hanya cadangan offline.
const CACHE = "isyarat-v10";
const INTI = [
  "./", "index.html", "manifest.webmanifest", "web/css/app.css", "web/ikon/ikon.svg",
  "web/js/app.js", "web/js/fitur.js", "web/js/inferensi.js", "web/js/penerjemah.js",
  "web/js/model.js", "web/js/kamera.js", "web/js/rekam.js",
  "kb/isyarat.json", "kb/aturan.json", "kb/aturan_kalimat.json", "kb/leksikon.txt",
];
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(INTI)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  const cdn = /cdn\.jsdelivr\.net|storage\.googleapis\.com/.test(url.host);
  if (url.origin !== location.origin && !cdn) return;
  e.respondWith(caches.open(CACHE).then(async (c) => {
    try {
      const r = await fetch(req);
      if (r.ok && (r.type === "basic" || r.type === "cors")) c.put(req, r.clone());
      return r;
    } catch (err) {
      const lama = await c.match(req);
      if (lama) return lama;
      throw err;
    }
  }));
});