// Port 1:1 dari core/translator.py: penghubung model ML (persepsi) dan sistem pakar (penalaran).

import { adaTangan, fiturFrame, fiturSekuens, telapakTerbuka } from "./fitur.js";
import { MesinInferensi, memoriAwal } from "./inferensi.js";

export const JENDELA_KATA_DETIK = 2.0;
export const MIN_DURASI_KATA_DETIK = 0.8;
export const PREDIKSI_KATA_TIAP = 3;
export const JENDELA_GERAK_DETIK = 1.5;
const UJUNG_JARI = [4, 8, 12, 16, 20];

/** Energi gerak (per detik): perubahan posisi ujung jari relatif pergelangan + gerak pergelangan,
 *  dinormalisasi ukuran tangan. Diam ~0-3 (getaran deteksi), jentikan/gerakan huruf J, R, Z biasanya > 8. */
export function energiGerak(buffer) {
  const nilai = [];
  for (let i = 1; i < buffer.length; i++) {
    const [ta, a] = buffer[i - 1]; const [tb, b] = buffer[i];
    const dt = Math.max(tb - ta, 1e-3);
    for (let h = 0; h < 2; h++) {
      const p = a[h]; const q = b[h];
      if (!p || !q) continue;
      const s = Math.hypot(p[27] - p[0], p[28] - p[1]) || 1;
      let jari = 0;
      for (const u of UJUNG_JARI) {
        jari += Math.hypot((q[u * 3] - q[0]) - (p[u * 3] - p[0]), (q[u * 3 + 1] - q[1]) - (p[u * 3 + 1] - p[1]));
      }
      const pergelangan = Math.hypot(q[0] - p[0], q[1] - p[1]);
      nilai.push((jari / 5 + pergelangan) / s / dt);
    }
  }
  if (nilai.length < 3) return 0;
  nilai.sort((x, y) => x - y);
  return nilai[Math.floor(nilai.length * 0.75)];
}
const LOG_DISEMBUNYIKAN = new Set(["R99", "R01", "R02"]);

export class Penerjemah {
  constructor(kb, model = { alfabet: null, kata: null }, mode = "alfabet") {
    this.kb = kb;
    this.mesin = new MesinInferensi(kb);
    this.model = model;
    this.reset(mode);
  }

  reset(mode = null) {
    mode = mode || this.wm?.mode || "alfabet";
    this.wm = memoriAwal(mode);
    this.log = [];
    this.top3 = [];
    this.tTangan = null;
    this.tMulaiStabil = null;
    this.labelSebelum = null;
    this.buffer = [];
    this.bufferGerak = [];
    this.hitungFrame = 0;
    this.stabilKata = 0;
    this.energi = 0;
  }

  setMode(mode) {
    if (mode === this.wm.mode) return;
    this.wm.mode = mode;
    this.wm.terakhir_dikonfirmasi = null;
    this.buffer = [];
    this.stabilKata = 0;
    this.labelSebelum = null;
  }

  /** Proses 1 frame landmark. t = waktu dalam detik. */
  proses(raw, t = performance.now() / 1000) {
    const wm = this.wm;
    const tangan = adaTangan(raw);
    wm.tangan_ada = tangan;
    wm.status = "";
    if (tangan) { this.tTangan = t; wm.jeda = 0; }
    else wm.jeda = this.tTangan === null ? 0 : t - this.tTangan;

    if (wm.mode === "alfabet") this.persepsiAlfabet(raw, tangan, t);
    else this.persepsiKata(raw, tangan, t);

    const jejak = this.mesin.jalankan(wm);
    this.catat(jejak, t);
    if (wm.reset_stabil) {
      wm.reset_stabil = false;
      this.tMulaiStabil = t;
      this.stabilKata = 0;
      if (wm.mode === "kata") this.buffer = [];
      this.bufferGerak = [];
    }
    return this.snapshot();
  }

  persepsiAlfabet(raw, tangan, t) {
    const wm = this.wm;
    const P = this.kb.parameter;
    const kosong = (status = "", conf = 0) => {
      wm.prediksi = null; wm.confidence = conf; wm.lama_stabil = 0; wm.status = status;
      this.labelSebelum = null;
    };
    // Huruf bergerak (mis. R = jentikan, J, Z): dikenali dari rangkaian frame bila tangan sedang bergerak.
    this.bufferGerak.push([t, raw]);
    while (this.bufferGerak.length && t - this.bufferGerak[0][0] > JENDELA_GERAK_DETIK) this.bufferGerak.shift();
    if (!tangan && wm.jeda >= 0.3) this.bufferGerak = [];
    this.hitungFrame++;
    this.energi = energiGerak(this.bufferGerak.slice(-8));
    if (tangan && this.model.gerak && this.energi >= (P.ambang_gerak ?? 4)) {
      this.labelSebelum = null;
      const bertangan = this.bufferGerak.filter(([, r]) => adaTangan(r));
      if (bertangan.length >= 6 && t - bertangan[0][0] >= 0.5 && this.hitungFrame % 2 === 0) {
        const f = fiturSekuens(this.bufferGerak.map(([, r]) => r));
        if (f) {
          const [label, conf, top3] = this.model.gerak.prediksi(f);
          this.top3 = top3;
          if (!label.startsWith("_") && conf >= Math.max(P.ambang_kata, P.ambang_huruf)) {
            wm.prediksi = label; wm.confidence = conf; wm.lama_stabil = P.stabil_huruf_detik;
            wm.status = "Huruf bergerak terdeteksi";
            return;
          }
        }
      }
      kosong("Gerakan terdeteksi…");
      return;
    }
    if (!tangan || !this.model.alfabet) { kosong(); this.top3 = []; return; }
    if (telapakTerbuka(raw)) { kosong("Bentuk tangan tidak dikenali sebagai huruf"); this.top3 = []; return; }
    const [label, conf, top3] = this.model.alfabet.prediksi(this.model.alfabet.fiturFrame(raw));
    this.top3 = top3;
    if (conf < P.ambang_huruf) {
      const asing = (this.model.alfabet.miripTerakhir ?? 1) < 0.5;
      kosong(asing ? "Bentuk tangan ini belum mirip rekaman mana pun. Rekam huruf ini di tab Rekam data."
        : `Kepercayaan belum memenuhi batas (${Math.round(conf * 100)}%)`, conf);
      return;
    }
    if (top3.length > 1 && conf - top3[1][1] < 0.08) { kosong("Bentuk tangan memerlukan validasi", conf); return; }
    if (label !== this.labelSebelum || conf < P.ambang_min) this.tMulaiStabil = t;
    this.labelSebelum = label;
    wm.prediksi = label; wm.confidence = conf;
    wm.lama_stabil = t - this.tMulaiStabil;
  }

  persepsiKata(raw, tangan, t) {
    const wm = this.wm;
    this.buffer.push([t, raw]);
    while (this.buffer.length && t - this.buffer[0][0] > JENDELA_KATA_DETIK) this.buffer.shift();
    this.hitungFrame++;
    if (!tangan || !this.model.kata) {
      wm.prediksi = null; wm.confidence = 0; wm.lama_stabil = 0;
      this.stabilKata = 0; this.labelSebelum = null; this.top3 = [];
      if (wm.jeda >= 0.3) this.buffer = [];
      return;
    }
    const pertama = this.buffer.find(([, r]) => adaTangan(r));
    if (t - pertama[0] < MIN_DURASI_KATA_DETIK) { wm.status = "Merekam gerakan…"; return; }
    if (this.hitungFrame % PREDIKSI_KATA_TIAP) return;
    const f = fiturSekuens(this.buffer.map(([, r]) => r));
    if (!f) return;
    const [label, conf, top3] = this.model.kata.prediksi(f);
    this.top3 = top3;
    if (label === this.labelSebelum && conf >= this.kb.parameter.ambang_min) this.stabilKata++;
    else this.stabilKata = 1;
    this.labelSebelum = label;
    wm.prediksi = label; wm.confidence = conf; wm.lama_stabil = this.stabilKata;
  }

  /** Paksa akhir kalimat (tombol Selesai / akhir video). */
  selesaikan(t = performance.now() / 1000) {
    Object.assign(this.wm, { tangan_ada: false, prediksi: null, confidence: 0, jeda: 999 });
    this.catat(this.mesin.jalankan(this.wm), t);
    return this.snapshot();
  }

  hapusTerakhir() {
    const wm = this.wm;
    if (wm.buffer_huruf) wm.buffer_huruf = wm.buffer_huruf.slice(0, -1);
    else if (wm.daftar_kata.length) {
      wm.daftar_kata = wm.daftar_kata.slice(0, -1);
      wm.kalimat_final = false; wm.kalimat = "";
    }
  }

  terapkanKoreksi() {
    const sk = this.wm.saran_koreksi;
    if (!sk) return;
    for (let i = this.wm.daftar_kata.length - 1; i >= 0; i--) {
      const tok = this.wm.daftar_kata[i];
      if (tok.id === "EJAAN") { Object.assign(tok, { teks: sk.saran, kelas_kata: "kata_eja" }); break; }
    }
    this.wm.saran_koreksi = null;
    if (this.wm.kalimat_final) [this.wm.kalimat] = this.mesin.penyusun.susun(this.wm.daftar_kata);
  }

  catat(jejak, t) {
    for (const j of jejak) if (!LOG_DISEMBUNYIKAN.has(j.aturan)) this.log.push({ t, ...j });
    if (this.log.length > 40) this.log = this.log.slice(-40);
  }

  snapshot() {
    const wm = this.wm;
    return {
      mode: wm.mode, tangan_ada: wm.tangan_ada, prediksi: wm.prediksi, confidence: wm.confidence,
      top3: [...this.top3], lama_stabil: wm.lama_stabil, status: wm.status,
      buffer_huruf: wm.buffer_huruf, daftar_kata: wm.daftar_kata.map((t) => t.teks),
      glosa: wm.daftar_kata.map((t) => (t.id !== "EJAAN" ? t.id : t.teks.toUpperCase())),
      kalimat: wm.kalimat, kalimat_final: wm.kalimat_final, riwayat: [...wm.riwayat],
      peringatan: [...wm.peringatan], saran: wm.saran, saran_koreksi: wm.saran_koreksi, log: [...this.log],
    };
  }
}

/** Jalankan mesin inferensi ASLI tanpa kamera (sama dengan simulasi() di Python). */
export function simulasi(urutan, kb) {
  const p = new Penerjemah(kb);
  let semua = [];
  const P = kb.parameter;
  for (const id of urutan) {
    const f = kb.frame(id);
    if (!f) throw new Error(`Isyarat '${id}' tidak ada di basis pengetahuan`);
    const mode = f.tipe === "huruf" ? "alfabet" : "kata";
    if (mode !== p.wm.mode) {
      Object.assign(p.wm, { tangan_ada: false, prediksi: null, jeda: P.jeda_kata_detik + 0.1 });
      semua = semua.concat(p.mesin.jalankan(p.wm));
      p.setMode(mode);
    }
    Object.assign(p.wm, { tangan_ada: true, prediksi: id, confidence: 1, lama_stabil: 99, jeda: 0 });
    semua = semua.concat(p.mesin.jalankan(p.wm));
    Object.assign(p.wm, { tangan_ada: false, prediksi: null, confidence: 0, jeda: P.reset_isyarat_detik + 0.05 });
    semua = semua.concat(p.mesin.jalankan(p.wm));
  }
  p.wm.jeda = 999;
  semua = semua.concat(p.mesin.jalankan(p.wm), p.mesin.jalankan(p.wm));
  return [p.snapshot(), semua.filter((j) => j.aturan !== "R99" && j.aturan !== "R01")];
}
