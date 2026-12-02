// Port 1:1 dari core/translator.py: penghubung model ML (persepsi) dan sistem pakar (penalaran).

import { adaTangan, fiturFrame, fiturSekuens, telapakTerbuka } from "./fitur.js";
import { MesinInferensi, memoriAwal } from "./inferensi.js";

export const JENDELA_KATA_DETIK = 2.0;
export const MIN_DURASI_KATA_DETIK = 0.8;
export const PREDIKSI_KATA_TIAP = 3;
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
    this.hitungFrame = 0;
    this.stabilKata = 0;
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
    if (!tangan || !this.model.alfabet) { kosong(); this.top3 = []; return; }
    if (telapakTerbuka(raw)) { kosong("Bentuk tangan tidak dikenali sebagai huruf"); this.top3 = []; return; }
    const [label, conf, top3] = this.model.alfabet.prediksi(fiturFrame(raw));
    this.top3 = top3;
    if (conf < P.ambang_huruf) { kosong(`Kepercayaan belum memenuhi batas (${Math.round(conf * 100)}%)`, conf); return; }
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
