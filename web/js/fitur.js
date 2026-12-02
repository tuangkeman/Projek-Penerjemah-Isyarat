// Port 1:1 dari core/features.py + bagian core/landmarks.py.
// Representasi landmark 1 frame: array 2 slot, tiap slot = null (tidak ada tangan)
// atau Float32Array(63) berisi [x,y,z] x 21 titik, ternormalisasi 0..1.

export const N_TANGAN = 2;
export const N_TITIK = 21;
export const PANJANG_SEKUENS = 16;
export const MIN_FRAME_BERTANGAN = 6;
export const DIM_STATIS = 130;
export const DIM_DINAMIS = 134;

export const SAMBUNGAN_TANGAN = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

export const landmarkKosong = () => [null, null];
export const adaTangan = (raw) => !!(raw[0] || raw[1]);
export const jumlahTangan = (raw) => (raw[0] ? 1 : 0) + (raw[1] ? 1 : 0);

const jarakXY = (a, i, b, j) => Math.hypot(a[i * 3] - b[j * 3], a[i * 3 + 1] - b[j * 3 + 1]);

/** Urutkan slot tangan berdasarkan x pergelangan; slot kosong di belakang. */
export function urutkanTangan(raw) {
  const ada = raw.filter(Boolean).sort((a, b) => a[0] - b[0]);
  return [ada[0] || null, ada[1] || null];
}

/** Redam jitter titik sendi tanpa mencampur tangan yang berpindah mendadak. */
export function haluskanLandmark(raw, sebelumnya, bobotBaru = 0.7, ambangLompatan = 0.25) {
  const w = Math.min(1, Math.max(0, bobotBaru));
  return raw.map((t, i) => {
    if (!t) return null;
    const lama = sebelumnya[i];
    if (lama && jarakXY(t, 0, lama, 0) <= ambangLompatan) {
      const h = new Float32Array(63);
      for (let k = 0; k < 63; k++) h[k] = w * t[k] + (1 - w) * lama[k];
      return h;
    }
    return t;
  });
}

/** Dua hasil landmark yang sebenarnya tangan yang sama. */
export function tanganDuplikat(a, b) {
  let total = 0;
  for (let i = 0; i < N_TITIK; i++) total += jarakXY(a, i, b, i);
  return jarakXY(a, 0, b, 0) < 0.08 && total / N_TITIK < 0.045;
}

/** Hasil HandLandmarker (MediaPipe JS) -> raw [2 slot]. */
export function dariMediaPipe(hasil) {
  const terpilih = [];
  for (const tangan of hasil.landmarks || []) {
    const k = new Float32Array(63);
    tangan.forEach((p, i) => { k[i * 3] = p.x; k[i * 3 + 1] = p.y; k[i * 3 + 2] = p.z; });
    if (terpilih.some((s) => tanganDuplikat(k, s))) continue;
    terpilih.push(k);
    if (terpilih.length === N_TANGAN) break;
  }
  return urutkanTangan([terpilih[0] || null, terpilih[1] || null]);
}

/** True bila satu tangan menunjukkan lima jari yang memanjang. */
export function telapakTerbuka(raw) {
  const pasangan = [[4, 3], [8, 6], [12, 10], [16, 14], [20, 18]];
  for (const t of raw) {
    if (!t) continue;
    let memanjang = 0;
    for (const [ujung, ruas] of pasangan) {
      if (jarakXY(t, ujung, t, 0) > jarakXY(t, ruas, t, 0) * 1.12) memanjang++;
    }
    return memanjang === 5;
  }
  return false;
}

function skala(t) {
  const s = jarakXY(t, 9, t, 0);
  return s > 1e-6 ? s : 1.0;
}

/** raw -> vektor fitur 1 frame (130, atau 134 bila denganPosisi). */
export function fiturFrame(raw, denganPosisi = false) {
  const out = new Float32Array(denganPosisi ? DIM_DINAMIS : DIM_STATIS);
  const sk = [];
  for (let i = 0; i < 2; i++) {
    const t = raw[i];
    if (!t) continue;
    const s = skala(t);
    sk.push(s);
    for (let j = 0; j < 21; j++) {
      for (let d = 0; d < 3; d++) out[i * 63 + j * 3 + d] = (t[j * 3 + d] - t[d]) / s;
    }
    out[126 + i] = 1;
  }
  if (raw[0] && raw[1]) {
    const s = (sk[0] + sk[1]) / 2;
    out[128] = (raw[1][0] - raw[0][0]) / s;
    out[129] = (raw[1][1] - raw[0][1]) / s;
  }
  if (denganPosisi) {
    for (let i = 0; i < 2; i++) {
      if (!raw[i]) continue;
      out[130 + i * 2] = raw[i][0];
      out[131 + i * 2] = raw[i][1];
    }
  }
  return out;
}

/** Balik horizontal (tangan kanan <-> kiri) untuk 1 frame. */
export function cermin(raw) {
  return urutkanTangan(raw.map((t) => {
    if (!t) return null;
    const c = new Float32Array(t);
    for (let j = 0; j < 21; j++) c[j * 3] = 1 - c[j * 3];
    return c;
  }));
}
export const cerminSekuens = (seq) => seq.map(cermin);

/** Pembulatan seperti numpy (round half to even). */
function bulatGenap(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function rapikanSekuens(seq) {
  let a = 0;
  let b = seq.length - 1;
  while (a <= b && !adaTangan(seq[a])) a++;
  while (b >= a && !adaTangan(seq[b])) b--;
  return a > b ? [] : seq.slice(a, b + 1);
}

export function resampleSekuens(seq, panjang = PANJANG_SEKUENS) {
  const n = seq.length;
  const hasil = [];
  for (let i = 0; i < panjang; i++) {
    const v = panjang === 1 ? 0 : (i * (n - 1)) / (panjang - 1);
    hasil.push(seq[bulatGenap(v)]);
  }
  return hasil;
}

/** seq = array frame raw -> Float32Array (16*134 + 134) atau null. */
export function fiturSekuens(seqAsli, panjang = PANJANG_SEKUENS) {
  let seq = rapikanSekuens(seqAsli);
  if (seq.length < 2) return null;
  const bertangan = seq.reduce((n, f) => n + (adaTangan(f) ? 1 : 0), 0);
  if (bertangan < MIN_FRAME_BERTANGAN) return null;
  seq = resampleSekuens(seq, panjang);
  const D = DIM_DINAMIS;
  const out = new Float32Array(panjang * D + D);
  seq.forEach((f, i) => out.set(fiturFrame(f, true), i * D));
  for (let tangan = 0; tangan < 2; tangan++) {
    const pertama = seq.findIndex((f) => f[tangan]);
    if (pertama < 0) continue;
    const ax = out[pertama * D + 130 + tangan * 2];
    const ay = out[pertama * D + 131 + tangan * 2];
    seq.forEach((f, i) => {
      if (!f[tangan]) return;
      out[i * D + 130 + tangan * 2] -= ax;
      out[i * D + 131 + tangan * 2] -= ay;
    });
  }
  const base = panjang * D;
  for (let d = 0; d < D; d++) {
    let s = 0;
    for (let i = 1; i < panjang; i++) s += Math.abs(out[i * D + d] - out[(i - 1) * D + d]);
    out[base + d] = s / (panjang - 1);
  }
  return out;
}

/** Frame raw -> Float32Array(126) dengan NaN untuk slot kosong (format .npy (2,21,3)). */
export function rawKeDatar(raw) {
  const a = new Float32Array(126).fill(NaN);
  raw.forEach((t, i) => { if (t) a.set(t, i * 63); });
  return a;
}
export function datarKeRaw(a, offset = 0) {
  return [0, 1].map((i) => (Number.isNaN(a[offset + i * 63]) ? null : a.slice(offset + i * 63, offset + i * 63 + 63)));
}
