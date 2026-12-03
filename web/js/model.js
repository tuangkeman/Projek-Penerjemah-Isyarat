// Model pengenal isyarat yang berjalan di browser.
// Format JSON "isyarat-web-model" (dibuat oleh scripts/ekspor_web.py atau dilatih di browser):
// { format, versi, tipe: "alfabet"|"kata", algoritma: "MLP"|"KNN", kelas: [...], dim,
//   scaler: {mean, scale}, lapisan: [{W:[in x out], b}] (MLP) | k, X, y (KNN) }
// Array numerik boleh berupa array biasa atau {dtype:"f32", shape, b64}.

import { fiturFrame, fiturFrameV2, fiturSekuens, cermin, cerminSekuens, augmentasiFrame, augmentasiSekuens, acakSeed } from "./fitur.js";

function dekode(a) {
  if (a && a.b64) {
    const bin = atob(a.b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return a.dtype === "i32" ? new Int32Array(u8.buffer) : new Float32Array(u8.buffer);
  }
  return Float32Array.from(a.flat ? a.flat(Infinity) : a);
}

function enkode(arr) {
  const f = arr instanceof Float32Array ? arr : Float32Array.from(arr);
  const u8 = new Uint8Array(f.buffer, f.byteOffset, f.byteLength);
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return { dtype: "f32", shape: [f.length], b64: btoa(s) };
}

export class ModelIsyarat {
  constructor(json, sumber = "") {
    if (json.format !== "isyarat-web-model") throw new Error("Bukan file model isyarat-web-model");
    this.json = json;
    this.sumber = sumber;
    this.tipe = json.tipe;
    this.algoritma = json.algoritma;
    this.kelas = json.kelas;
    this.dim = json.dim;
    this.versiFitur = json.versi_fitur || 1;
    this.mean = dekode(json.scaler.mean);
    this.scale = dekode(json.scaler.scale);
    if (this.algoritma === "MLP") {
      this.lapisan = json.lapisan.map((l) => ({ W: dekode(l.W), b: dekode(l.b), nIn: l.n_in, nOut: l.n_out }));
      this.aktivasi = json.aktivasi || "relu";
    } else if (this.algoritma === "KNN") {
      this.k = json.k || 5;
      this.X = dekode(json.X);
      this.y = Int32Array.from(json.y.b64 ? dekode(json.y) : json.y);
      this.n = this.y.length;
      this.ambang = json.ambang || null; // mode satu label: jarak tipikal antar-sampel
      this.jarakTipikal = json.jarak_tipikal || null; // multi-label: untuk menolak bentuk yang belum pernah direkam
    } else {
      throw new Error(`Algoritma ${this.algoritma} belum didukung di browser`);
    }
  }

  /** Fitur 1 frame sesuai versi fitur model (v1 lama atau v2 yang lebih tahan rotasi). */
  fiturFrame(raw) { return this.versiFitur >= 2 ? fiturFrameV2(raw) : fiturFrame(raw); }

  standar(f) {
    const x = new Float32Array(this.dim);
    for (let i = 0; i < this.dim; i++) x[i] = (f[i] - this.mean[i]) / this.scale[i];
    return x;
  }

  proba(f) {
    const x = this.standar(f);
    return this.algoritma === "MLP" ? this.probaMLP(x) : this.probaKNN(x);
  }

  probaMLP(x) {
    let h = x;
    this.lapisan.forEach((l, li) => {
      const o = new Float32Array(l.nOut);
      o.set(l.b);
      for (let i = 0; i < l.nIn; i++) {
        const v = h[i];
        if (v === 0) continue;
        const baris = i * l.nOut;
        for (let j = 0; j < l.nOut; j++) o[j] += v * l.W[baris + j];
      }
      const terakhir = li === this.lapisan.length - 1;
      if (!terakhir) {
        for (let j = 0; j < o.length; j++) {
          o[j] = this.aktivasi === "relu" ? Math.max(0, o[j]) : this.aktivasi === "tanh" ? Math.tanh(o[j]) : 1 / (1 + Math.exp(-o[j]));
        }
      }
      h = o;
    });
    if (h.length === 1) { const p = 1 / (1 + Math.exp(-h[0])); return [1 - p, p]; }
    const m = Math.max(...h);
    const e = Array.from(h, (v) => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  probaKNN(x) {
    if (this.ambang) return this.probaSatuLabel(x);
    const d = this.dim;
    const k = Math.min(this.k, this.n);
    const top = [];
    for (let i = 0; i < this.n; i++) {
      let s = 0;
      const o = i * d;
      for (let j = 0; j < d; j++) { const t = x[j] - this.X[o + j]; s += t * t; }
      if (top.length < k) { top.push([s, i]); top.sort((a, b) => a[0] - b[0]); }
      else if (s < top[k - 1][0]) { top[k - 1] = [s, i]; top.sort((a, b) => a[0] - b[0]); }
    }
    const p = new Array(this.kelas.length).fill(0);
    const nol = top.filter(([s]) => s === 0);
    if (nol.length) nol.forEach(([, i]) => { p[this.y[i]] += 1; });
    else top.forEach(([s, i]) => { p[this.y[i]] += 1 / Math.sqrt(s); });
    const tot = p.reduce((a, b) => a + b, 0) || 1;
    this.jarakTerakhir = Math.sqrt(top[0][0]);
    let mirip = 1;
    if (this.jarakTipikal) {
      // Bentuk yang jauh dari SEMUA rekaman tidak boleh diberi keyakinan tinggi (mis. "I 100%").
      const r = Math.sqrt(top[0][0]) / (2 * this.jarakTipikal);
      mirip = 1 / (1 + r ** 4);
      this.miripTerakhir = mirip;
    }
    return p.map((v) => (v / tot) * mirip);
  }

  /** Mode satu label: seberapa mirip gerakan dengan rekaman (bukan perbandingan antar-label). */
  jarakTerdekat(x, k, kecuali = -1) {
    const d = this.dim;
    const top = [];
    for (let i = 0; i < this.n; i++) {
      if (this.sumberIdx && this.sumberIdx[i] === kecuali) continue;
      let s = 0;
      const o = i * d;
      for (let j = 0; j < d; j++) { const t = x[j] - this.X[o + j]; s += t * t; }
      top.push(Math.sqrt(s));
    }
    top.sort((a, b) => a - b);
    const kk = Math.min(k, top.length);
    return top.slice(0, kk).reduce((a, b) => a + b, 0) / kk;
  }

  probaSatuLabel(x) {
    const r = this.jarakTerdekat(x, 3) / this.ambang;
    const p = 1 / (1 + r ** 4); // r=1 (jarak tipikal) -> 0.5, lebih dekat -> mendekati 1
    return [p, 1 - p];
  }

  /** -> [label, confidence, top3[[label, p]]] (sama dengan ModelIsyarat.prediksi di Python). */
  prediksi(f) {
    const p = this.proba(f);
    const urut = p.map((v, i) => [this.kelas[i], v]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    return [urut[0][0], urut[0][1], urut];
  }
}

export const MAKS_TIM = 40;
export const MAKS_EXT = 15;   // hasil uji: 15 sampel publik/huruf paling seimbang

/** Latih KNN dari sampel rekaman di browser.
 * Alfabet: fitur versi 2 + cermin + 4 augmentasi rotasi/skala per sampel, tanpa standardisasi
 * (hasil uji: jauh lebih tahan kondisi kamera langsung dibanding fitur lama).
 * Kata: fitur sekuens + cermin, dengan standardisasi (seperti latih_model.py). */
export function latihKNN(tipe, sampel, k = 5, opsi = {}) {
  const MAKS_EXT_ = opsi.maksExt ?? MAKS_EXT;
  const X = [];
  const yLabel = [];
  const sumber = [];
  const acak = acakSeed(42);
  // Seimbangkan: label dengan sampel jauh lebih banyak (mis. I=100) tidak boleh mendominasi tetangga.
  // Rekaman tim dan sampel dataset publik (ext) dibatasi terpisah, jadi rekaman tim tidak pernah
  // tergeser oleh data publik yang jumlahnya ratusan.
  const ambil = (arr, maks) => (arr.length <= maks ? arr
    : Array.from({ length: maks }, (_, i) => arr[Math.floor((i * arr.length) / maks)]));
  const perLabel = {};
  for (const s of sampel) {
    const g = (perLabel[s.label] = perLabel[s.label] || { tim: [], ext: [] });
    (s.ext ? g.ext : g.tim).push(s);
  }
  sampel = Object.values(perLabel).flatMap((g) => [...ambil(g.tim, MAKS_TIM), ...ambil(g.ext, MAKS_EXT_)]);
  const nExt = Object.fromEntries(Object.entries(perLabel).map(([k, g]) => [k, g.ext.length]));
  for (const [si, s] of sampel.entries()) {
    let varian;
    if (tipe === "alfabet") {
      varian = [s.raw, cermin(s.raw)];
      for (let a = 0; a < 4; a++) varian.push(augmentasiFrame(varian[a % 2], acak));
    } else {
      varian = [s.seq, cerminSekuens(s.seq)];
      // kata publik yang sampelnya sedikit (< 5): tambah variasi supaya tidak kalah dengan rekaman tim
      if (s.ext && nExt[s.label] < 5) for (let a = 0; a < (opsi.augKata ?? 6); a++) varian.push(augmentasiSekuens(varian[a % 2], acak));
    }
    for (const v of varian) {
      const f = tipe === "alfabet" ? fiturFrameV2(v) : fiturSekuens(v);
      if (f) { X.push(f); yLabel.push(s.label); sumber.push(si); }
    }
  }
  if (!X.length) throw new Error("Belum ada sampel yang valid untuk dilatih.");
  const pakaiSkala = tipe !== "alfabet";
  const kelas = [...new Set(yLabel)].sort();
  const dim = X[0].length;
  const n = X.length;
  const mean = new Float32Array(dim);
  const scale = new Float32Array(dim);
  for (const f of X) for (let j = 0; j < dim; j++) mean[j] += f[j] / n;
  for (const f of X) for (let j = 0; j < dim; j++) scale[j] += (f[j] - mean[j]) ** 2 / n;
  for (let j = 0; j < dim; j++) { const s = Math.sqrt(scale[j]); scale[j] = s > 1e-12 ? s : 1; }
  if (!pakaiSkala) { mean.fill(0); scale.fill(1); }
  const Xs = new Float32Array(n * dim);
  X.forEach((f, i) => { for (let j = 0; j < dim; j++) Xs[i * dim + j] = (f[j] - mean[j]) / scale[j]; });
  let ambang = null;
  if (kelas.length === 1) {
    // Satu label saja: hitung jarak tipikal tiap sampel ke sampel LAIN (bukan dirinya/cerminnya),
    // dipakai sebagai batas "cukup mirip". Kelas kedua "_LAIN" = gerakan lain.
    const tmp = new ModelIsyarat({ format: "isyarat-web-model", tipe, algoritma: "KNN", kelas, dim, k,
      scaler: { mean: enkode(mean), scale: enkode(scale) }, X: enkode(Xs), y: yLabel.map(() => 0) });
    tmp.sumberIdx = sumber;
    const jarak = [];
    for (let i = 0; i < n; i++) jarak.push(tmp.jarakTerdekat(Xs.subarray(i * dim, (i + 1) * dim), 3, sumber[i]));
    jarak.sort((a, b) => a - b);
    ambang = 1.3 * jarak[Math.floor(jarak.length * 0.8)] || 1;
    kelas.push("_LAIN");
  }
  // Multi-label (alfabet DAN kata): jarak tipikal antar-sampel BERBEDA (leave-one-out) dipakai untuk
  // menolak bentuk/gerakan yang belum pernah direkam (confidence turun, bukan dipaksa jadi label terdekat).
  // Tanpa ini KNN hanya menghitung suara tetangga, jadi gerakan APA PUN selalu jadi "TIDAK 100%"
  // selama 5 tetangga terdekatnya kebetulan sama-sama TIDAK, sejauh apa pun jaraknya.
  let jarakTipikal = null;
  if (ambang === null && kelas.length > 1) {
    const tmp = new ModelIsyarat({ format: "isyarat-web-model", tipe, algoritma: "KNN", kelas, dim, k,
      scaler: { mean: enkode(mean), scale: enkode(scale) }, X: enkode(Xs), y: yLabel.map((l) => kelas.indexOf(l)) });
    tmp.sumberIdx = sumber;
    const maksContoh = tipe === "alfabet" ? 300 : 120;   // fitur kata sangat panjang, contoh lebih sedikit agar cepat
    const langkah = Math.max(1, Math.floor(n / maksContoh));
    const jarak = [];
    for (let i = 0; i < n; i += langkah) jarak.push(tmp.jarakTerdekat(Xs.subarray(i * dim, (i + 1) * dim), 3, sumber[i]));
    jarak.sort((a, b) => a - b);
    jarakTipikal = jarak[Math.floor(jarak.length * 0.8)] || null;
  }
  const json = {
    format: "isyarat-web-model", versi: 1, tipe, algoritma: "KNN", k, kelas, dim, ambang, jarak_tipikal: jarakTipikal,
    versi_fitur: tipe === "alfabet" ? 2 : 1,
    dibuat: new Date().toISOString(), sumber: "rekaman browser", n_sampel: sampel.length,
    scaler: { mean: enkode(mean), scale: enkode(scale) },
    X: enkode(Xs), y: yLabel.map((l) => kelas.indexOf(l)),
  };
  return new ModelIsyarat(json, "pribadi");
}

export async function muatModelDariURL(url) {
  try {
    const r = await fetch(url, { cache: "no-cache" });
    if (!r.ok) return null;
    return new ModelIsyarat(await r.json(), url);
  } catch (e) {
    console.warn("[model] gagal memuat", url, e);
    return null;
  }
}