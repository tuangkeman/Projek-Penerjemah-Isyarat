// Model pengenal isyarat yang berjalan di browser.
// Format JSON "isyarat-web-model" (dibuat oleh scripts/ekspor_web.py atau dilatih di browser):
// { format, versi, tipe: "alfabet"|"kata", algoritma: "MLP"|"KNN", kelas: [...], dim,
//   scaler: {mean, scale}, lapisan: [{W:[in x out], b}] (MLP) | k, X, y (KNN) }
// Array numerik boleh berupa array biasa atau {dtype:"f32", shape, b64}.

import { fiturFrame, fiturSekuens, cermin, cerminSekuens } from "./fitur.js";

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
    } else {
      throw new Error(`Algoritma ${this.algoritma} belum didukung di browser`);
    }
  }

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
    return p.map((v) => v / tot);
  }

  /** -> [label, confidence, top3[[label, p]]] (sama dengan ModelIsyarat.prediksi di Python). */
  prediksi(f) {
    const p = this.proba(f);
    const urut = p.map((v, i) => [this.kelas[i], v]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    return [urut[0][0], urut[0][1], urut];
  }
}

/** Latih KNN dari sampel rekaman di browser (dengan augmentasi cermin, seperti latih_model.py). */
export function latihKNN(tipe, sampel, k = 5) {
  const X = [];
  const yLabel = [];
  for (const s of sampel) {
    const varian = tipe === "alfabet" ? [s.raw, cermin(s.raw)] : [s.seq, cerminSekuens(s.seq)];
    for (const v of varian) {
      const f = tipe === "alfabet" ? fiturFrame(v) : fiturSekuens(v);
      if (f) { X.push(f); yLabel.push(s.label); }
    }
  }
  if (!X.length) throw new Error("Belum ada sampel yang valid untuk dilatih.");
  const kelas = [...new Set(yLabel)].sort();
  const dim = X[0].length;
  const n = X.length;
  const mean = new Float32Array(dim);
  const scale = new Float32Array(dim);
  for (const f of X) for (let j = 0; j < dim; j++) mean[j] += f[j] / n;
  for (const f of X) for (let j = 0; j < dim; j++) scale[j] += (f[j] - mean[j]) ** 2 / n;
  for (let j = 0; j < dim; j++) { const s = Math.sqrt(scale[j]); scale[j] = s > 1e-12 ? s : 1; }
  const Xs = new Float32Array(n * dim);
  X.forEach((f, i) => { for (let j = 0; j < dim; j++) Xs[i * dim + j] = (f[j] - mean[j]) / scale[j]; });
  const json = {
    format: "isyarat-web-model", versi: 1, tipe, algoritma: "KNN", k, kelas, dim,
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
