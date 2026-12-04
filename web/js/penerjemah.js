// Port 1:1 dari core/translator.py: penghubung model ML (persepsi) dan sistem pakar (penalaran).

import { adaTangan, fiturFrame, fiturSekuens, telapakTerbuka } from "./fitur.js";
import { MesinInferensi, memoriAwal } from "./inferensi.js";

export const JENDELA_KATA_DETIK = 2.0;
export const MIN_DURASI_KATA_DETIK = 0.8;
export const PREDIKSI_KATA_TIAP = 3;
export const JENDELA_GERAK_DETIK = 1.5;
const UJUNG_JARI = [4, 8, 12, 16, 20];

/** Kepekaan mode Kata. Kata hanya dinilai SEKALI per gerakan utuh (mulai bergerak -> tangan
 *  berhenti/turun), lalu harus cukup yakin DAN jelas lebih unggul dari kata kedua. */
export const KEPEKAAN_KATA = {
  cepat: { label: "Cepat", yakin: 0.55, selisih: 0.1, minDurasi: 0.4, diamDetik: 0.3 },
  seimbang: { label: "Seimbang", yakin: 0.55, selisih: 0.2, minDurasi: 0.5, diamDetik: 0.4 },
  teliti: { label: "Teliti", yakin: 0.65, selisih: 0.35, minDurasi: 0.6, diamDetik: 0.5 },
};
/** Keseimbangan Mode Campuran antara huruf (tangan diam) dan kata (gerakan). */
export const KESEIMBANGAN_CAMPURAN = {
  huruf: { label: "Lebih ke huruf", tahan: 0.5, ambigu: 0.45, bonus: 0.15, buangHurufTunggal: false },
  seimbang: { label: "Seimbang", tahan: 0.7, ambigu: 0.45, bonus: 0.1, buangHurufTunggal: true },
  kata: { label: "Lebih ke kata", tahan: 1.0, ambigu: 0.3, bonus: 0, buangHurufTunggal: true },
};
const ENERGI_MULAI = 5;      // gerakan disengaja (diam/getaran deteksi biasanya 0-3)
const ENERGI_DIAM = 4;
const EJA_TUNGGU = 4.0;   // setelah satu huruf terbaca, tunggu sekian detik untuk huruf berikutnya (kata dimatikan)
const JEDA_KATA_SAMA = 2.0;  // kata yang sama dalam jeda ini dianggap sisa gerakan yang sama (bukan diulang sengaja)
const MAKS_SEGMEN_DETIK = 3.5;
const PRA_REKAM_DETIK = 0.3;  // frame sebelum gerakan terdeteksi ikut disimpan
const TANGAN_HILANG_DETIK = 0.25;
/** Penyetelan segmentasi (dikalibrasi dari klip rekaman tim). */
export const OPSI_SEGMEN = {
  potongEkor: 0.15,
  energiMulai: ENERGI_MULAI,
  statisDetik: 1.0,      // tangan ditahan selama ini tanpa gerakan besar -> coba kenali kata "diam" (mis. SAYA)
  statisYakin: 0, statisSelisih: 0, statisTambah: 0.2,
  singkatTambah: 0.1,
  konteks: true, utuh: true, sepakat: 0.05,
  kataKecilCampuran: true, kataKecilTambah: 0.1, bandingHuruf: true,
  statis: false, akhirTurun: false, turunDetik: 0.6,   // jalur kata tanpa gerak: diuji, terlalu banyak kata palsu -> mati    // gerakan singkat tetap dinilai, tapi syarat yakin/selisih dinaikkan sebanyak ini
};
const RIWAYAT_DETIK = MAKS_SEGMEN_DETIK;
const POTONG_EKOR_DETIK_ = () => OPSI_SEGMEN.potongEkor;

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
    mode = mode || this.modeUtama || this.wm?.mode || "alfabet";
    this.modeUtama = mode;
    this.wm = memoriAwal(mode === "campuran" ? "alfabet" : mode);
    this.kunciHuruf = false;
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
    this.seg = { tahap: "siap", frames: [], t0: 0, tDiam: null, tGerakAkhir: 0 };
    this.riwayatPendek = [];
    this.riwayatPanjang = [];
    this.statisDicoba = false;
    this.tampil = null;
    this.kataAkhir = null; this.tKataAkhir = -999;
    this.kepekaan = this.kepekaan || "seimbang";
    this.keseimbangan = this.keseimbangan || "seimbang";
    this.panjangEja = 0; this.tHurufTerakhir = -99;
  }

  setKepekaan(k) { if (KEPEKAAN_KATA[k]) this.kepekaan = k; }
  setKeseimbangan(k) { if (KESEIMBANGAN_CAMPURAN[k]) this.keseimbangan = k; }

  setMode(mode) {
    if (mode === this.modeUtama) return;
    this.modeUtama = mode;
    this.wm.mode = mode === "campuran" ? "alfabet" : mode;
    this.kunciHuruf = false;
    this.wm.terakhir_dikonfirmasi = null;
    this.buffer = [];
    this.stabilKata = 0;
    this.labelSebelum = null;
    this.seg = { tahap: "siap", frames: [], t0: 0, tDiam: null, tGerakAkhir: 0 };
    this.riwayatPendek = [];
  }

  /** Proses 1 frame landmark. t = waktu dalam detik. */
  proses(raw, t = performance.now() / 1000) {
    const wm = this.wm;
    this.tSekarang = t;
    const tangan = adaTangan(raw);
    wm.tangan_ada = tangan;
    wm.status = "";
    if (tangan) { this.tTangan = t; wm.jeda = 0; }
    else wm.jeda = this.tTangan === null ? 0 : t - this.tTangan;

    if (this.modeUtama === "campuran") this.persepsiCampuran(raw, tangan, t);
    else if (wm.mode === "alfabet") this.persepsiAlfabet(raw, tangan, t);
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
    this.poseHuruf(raw, tangan, t, kosong);
  }

  /** Huruf dari bentuk tangan yang ditahan (1 frame, model pose). */
  poseHuruf(raw, tangan, t, kosong) {
    const wm = this.wm;
    const P = this.kb.parameter;
    if (!tangan || !this.model.alfabet) { kosong(); this.top3 = []; return; }
    if (telapakTerbuka(raw)) { kosong("Bentuk tangan tidak dikenali sebagai huruf"); this.top3 = []; return; }
    const [label, conf, top3] = this.model.alfabet.prediksi(this.model.alfabet.fiturFrame(raw));
    this.top3 = top3;
    if (conf < P.ambang_huruf) {
      const asing = (this.model.alfabet.miripTerakhir ?? 1) < 0.5;
      kosong(asing ? "Bentuk tangan ini belum ada"
        : `Kepercayaan belum memenuhi batas (${Math.round(conf * 100)}%)`, conf);
      return;
    }
    if (top3.length > 1 && conf - top3[1][1] < 0.08) { kosong("Bentuk tangan memerlukan validasi", conf); return; }
    if (label !== this.labelSebelum || conf < P.ambang_min) this.tMulaiStabil = t;
    this.labelSebelum = label;
    wm.prediksi = label; wm.confidence = conf;
    wm.lama_stabil = t - this.tMulaiStabil;
  }

  /** Mode Campuran: tangan DIAM membentuk huruf -> ejaan (mis. L-E-V-I);
   *  gerakan utuh yang disengaja -> kata (atau huruf bergerak seperti J/Z), dengan aturan segmen yang sama
   *  seperti mode Kata. Kata yang masuk saat masih ada ejaan, ejaannya ditutup dulu jadi satu kata. */
  persepsiCampuran(raw, tangan, t) {
    const wm = this.wm;
    const K = KEPEKAAN_KATA[this.kepekaan] || KEPEKAAN_KATA.seimbang;
    const B = KESEIMBANGAN_CAMPURAN[this.keseimbangan] || KESEIMBANGAN_CAMPURAN.seimbang;
    wm.mode = "alfabet";
    // catat kapan huruf terakhir masuk ejaan (untuk membuang huruf nyasar sebelum kata)
    if (wm.buffer_huruf.length > this.panjangEja) this.tHurufTerakhir = t;
    this.panjangEja = wm.buffer_huruf.length;
    // MODE EJA OTOMATIS: ada huruf di ejaan & baru saja masuk -> jangan pindah ke kata, dan jeda tangan turun
    // tidak menutup kata/kalimat sampai EJA_TUNGGU detik sejak huruf terakhir.
    const ejaAktif = wm.buffer_huruf.length > 0 && t - this.tHurufTerakhir < EJA_TUNGGU;
    if (ejaAktif && !tangan) {
      const batas = Math.min((this.kb.parameter.jeda_kata_detik ?? 1.2) - 0.2, 1.0);
      if (wm.jeda > batas) wm.jeda = batas;
    }
    // huruf harus ditahan lebih lama dari mode Alfabet (B.tahan detik) supaya pose awal/akhir kata tidak jadi huruf
    const hurufDiam = () => {
      this.poseHuruf(raw, tangan, t, kosong);
      if (wm.prediksi) wm.lama_stabil *= (this.kb.parameter.stabil_huruf_detik || 0.5) / B.tahan;
    };
    wm.prediksi = null; wm.confidence = 0; wm.lama_stabil = 0;
    const kosong = (status = "", conf = 0) => {
      wm.prediksi = null; wm.confidence = conf; wm.lama_stabil = 0; wm.status = status;
      this.labelSebelum = null;
    };
    this.riwayatPendek.push([t, raw]);
    while (this.riwayatPendek.length && t - this.riwayatPendek[0][0] > PRA_REKAM_DETIK) this.riwayatPendek.shift();
    const e = tangan ? energiGerak(this.riwayatPendek) : 0;
    const ePendek = tangan ? energiGerak(this.riwayatPendek.slice(-4)) : 0;   // untuk mengukur lama gerak sebenarnya
    this.energi = e;
    this.catatRiwayat(raw, tangan, t);
    if (!tangan && wm.jeda >= 0.3) this.kunciHuruf = false;
    // satu huruf saja lalu tangan turun = biasanya pose nyasar, bukan ejaan (mengeja 1 huruf: pakai mode Alfabet)
    if (!tangan && !ejaAktif && B.buangHurufTunggal && wm.buffer_huruf.length === 1 && wm.jeda >= (this.kb.parameter.jeda_kata_detik ?? 1.2) - 0.15) {
      this.catat([{ aturan: "C02", nama: "Huruf tunggal diabaikan", penjelasan: "", detail: [`huruf '${wm.buffer_huruf}' sendirian tidak dijadikan kata`], konflik: [] }], t);
      wm.buffer_huruf = ""; this.panjangEja = 0;
    }
    const seg = this.seg;
    if (seg.tahap === "tenang") {
      if (!tangan || e < ENERGI_DIAM) seg.tahap = "siap";
      else { kosong("Turunkan atau diamkan tangan sebentar…"); return; }
    }
    if (seg.tahap === "siap") {
      if (tangan && e >= ENERGI_MULAI && (this.model.kata || this.model.gerak) && !ejaAktif) {
        Object.assign(seg, { tahap: "rekam", frames: [...this.riwayatPendek], t0: this.riwayatPendek[0][0], tMulaiGerak: t, tDiam: null, tGerakAkhir: t });
        kosong("Gerakan terdeteksi…");
        return;
      }
      if (this.kunciHuruf) { kosong("Diamkan atau turunkan tangan untuk isyarat berikutnya"); return; }
      if (tangan && e >= ENERGI_DIAM) {
        // tangan mulai bergerak (mungkin awal kata): jangan kunci huruf dulu
        kosong("…"); this.tMulaiStabil = t;
        return;
      }
      // tangan diam -> huruf
      const tunda = this.pesanTahan && t < this.pesanTahan[1] ? this.pesanTahan[0] : "";
      hurufDiam();
      if (!wm.prediksi && tunda) wm.status = tunda;
      return;
    }
    // sedang merekam gerakan
    seg.frames.push([t, raw]);
    const minKata = 0.25;   // di bawah ini pasti pergantian huruf; 0,25-0,45 dtk: kata hanya bila sangat yakin
    const AMBIGU = B.ambigu;   // pergantian antar-huruf saat mengeja biasanya singkat
    const lamaGerak = () => seg.tGerakAkhir - seg.tMulaiGerak;
    let selesai = null;
    if (!tangan) { if (wm.jeda >= TANGAN_HILANG_DETIK) selesai = "tangan turun"; }
    else if (e < ENERGI_DIAM) {
      seg.tDiam = seg.tDiam ?? t;
      if (t - seg.tDiam >= K.diamDetik) selesai = "tangan berhenti";
    } else {
      if (seg.tDiam !== null) { this.labelSebelum = null; }   // bergerak lagi: huruf yang sempat dibaca batal
      seg.tDiam = null;
    }
    if (tangan && ePendek >= ENERGI_DIAM) seg.tGerakAkhir = t;
    if (!selesai && t - seg.t0 >= MAKS_SEGMEN_DETIK) selesai = "batas waktu";
    if (!selesai) {
      if (seg.tDiam !== null && lamaGerak() < AMBIGU && tangan) {
        // gerakan singkat lalu diam: kemungkinan pindah huruf. Bentuk tangan mulai dibaca (belum dikonfirmasi).
        this.poseHuruf(raw, tangan, t, kosong);
        const p = wm.prediksi;
        kosong(p ? `Huruf ${p}? tahan…` : "Menunggu…");
        this.labelSebelum = p;
        return;
      }
      kosong(seg.tDiam !== null ? "Menunggu gerakan selesai…" : `Merekam gerakan… ${(t - seg.t0).toFixed(1)} dtk`);
      return;
    }
    // bentuk tangan di akhir gerakan lebih mirip huruf daripada kata? (pindah huruf saat mengeja)
    const hurufAkhir = () => {
      if (!tangan || !this.model.alfabet || telapakTerbuka(raw)) return 0;
      return this.model.alfabet.prediksi(this.model.alfabet.fiturFrame(raw))[1];
    };
    // gerakan sangat singkat: biasanya pindah huruf. Tetap jadi kata bila model kata SANGAT yakin
    // dan bentuk tangan akhirnya tidak lebih mirip huruf (kata dengan gerak kecil, mis. TULI, SAYA).
    let kataKecil = null;
    if (lamaGerak() < minKata && OPSI_SEGMEN.kataKecilCampuran && this.model.kata) {
      const k = this.kandidatKata([seg.frames]);
      const tambah = B.bonus + OPSI_SEGMEN.kataKecilTambah;
      if (k && !k.label.startsWith("_") && k.conf >= K.yakin + tambah && k.selisih >= K.selisih + tambah && hurufAkhir() < k.conf) kataKecil = k;
    }
    // pergantian antar-huruf saat mengeja itu singkat: bukan kata, abaikan
    if (lamaGerak() < minKata && !kataKecil) {
      this.seg = { tahap: "siap", frames: [], t0: 0, tDiam: null, tGerakAkhir: 0 };
      this.kunciHuruf = false;
      if (tangan) hurufDiam();
      return;
    }
    const durasiGerakC = lamaGerak();
    // nilai dengan model kata DAN model huruf bergerak, pakai yang paling yakin
    const kand = [];
    const potong = seg.frames.filter(([tf]) => tf <= seg.tGerakAkhir + POTONG_EKOR_DETIK_());
    const frames = (potong.length >= 4 ? potong : seg.frames).map(([, r]) => r);
    const t0Seg = seg.t0;
    this.seg = { tahap: selesai === "batas waktu" ? "tenang" : "siap", frames: [], t0: 0, tDiam: null, tGerakAkhir: 0 };
    const f = fiturSekuens(frames);
    if (f && this.model.gerak) {
      const [label, conf, top3] = this.model.gerak.prediksi(f);
      if (!label.startsWith("_")) kand.push({ jenis: "huruf", label, conf, selisih: conf - (top3[1]?.[1] ?? 0), top3 });
    }
    if (this.model.kata) {
      // kata: nilai juga gerakan utuh + pose yang ditahan sebelumnya (kata dengan gerak kecil)
      // (hanya untuk gerakan yang tidak singkat: gerakan singkat saat mengeja = pindah huruf)
      const panjang = durasiGerakC >= AMBIGU + (OPSI_SEGMEN.campurTambah ?? 0);
      const utuh = OPSI_SEGMEN.utuh && panjang ? seg.frames : null;
      const konteks = OPSI_SEGMEN.konteks && panjang ? this.riwayatPanjang.filter(([tf]) => tf >= t0Seg - 1.0 && tf <= t) : null;
      const k = this.kandidatKata([potong.length >= 4 ? potong : seg.frames, utuh, konteks]);
      if (k && !k.label.startsWith("_")) kand.push({ jenis: "kata", ...k });
    }
    if (kataKecil) kand.push({ jenis: "kata", ...kataKecil });
    kand.sort((a, b) => b.conf - a.conf);
    const best = kand[0];
    const P = this.kb.parameter;
    const singkat = durasiGerakC < AMBIGU;
    if (singkat && !kataKecil && (!best || best.conf < K.yakin + B.bonus || best.selisih < K.selisih + B.bonus
        || (OPSI_SEGMEN.bandingHuruf && best.jenis === "kata" && hurufAkhir() >= best.conf))) {
      // gerakan pendek yang tidak meyakinkan sebagai kata = pergantian huruf
      this.kunciHuruf = false;
      if (tangan) hurufDiam();
      return;
    }
    // tangan naik pelan ke bentuk huruf lalu ditahan: gerakan naiknya bukan kata. Bentuk akhir yang sudah sangat
    // dikenali sebagai huruf + gerakan di bawah 1 dtk -> baca sebagai huruf, bukan kata.
    if (!singkat && !kataKecil && best && best.jenis === "kata" && durasiGerakC < 1.0 && hurufAkhir() >= 0.9) {
      this.kunciHuruf = false;
      if (tangan) hurufDiam();
      return;
    }
    if (!best || best.conf < K.yakin || best.selisih < K.selisih) {
      this.pesanTahan = [best ? `Belum yakin (${best.label.replace(/_/g, " ")}? ${Math.round(best.conf * 100)}%). Ulangi lebih jelas.` : "Gerakan tidak dikenali.", t + 1.8];
      kosong(this.pesanTahan[0]);
      this.tMulaiStabil = t; this.labelSebelum = null;
      return;
    }
    this.top3 = best.top3;
    if (best.jenis === "kata" && best.label === this.kataAkhir && t - this.tKataAkhir < JEDA_KATA_SAMA) {
      this.kunciHuruf = true; kosong(); return;   // kata kembar: sisa gerakan sebelumnya, abaikan
    }
    if (best.jenis === "kata") {
      this.kataAkhir = best.label; this.tKataAkhir = t;
      // satu huruf yang masuk tepat sebelum kata hampir selalu pose awal kata itu: buang
      if (B.buangHurufTunggal && wm.buffer_huruf.length === 1) {
        this.catat([{ aturan: "C01", nama: "Huruf nyasar dibuang", penjelasan: "", detail: [`huruf '${wm.buffer_huruf}' sebelum kata ${best.label} dianggap awal gerakan`], konflik: [] }], t);
        wm.buffer_huruf = ""; this.panjangEja = 0;
      }
      // ejaan yang belum selesai ditutup dulu (mis. "LEVI" lalu kata "TINGGAL")
      if (wm.buffer_huruf) {
        const jeda = Math.min(P.jeda_kata_detik + 0.01, P.jeda_kalimat_detik - 0.01);   // R30 saja, kalimat belum ditutup
        this.catat(this.mesin.jalankan(Object.assign(wm, { tangan_ada: false, jeda, prediksi: null })), t);
      }
      Object.assign(wm, { tangan_ada: tangan, jeda: 0, mode: "kata", terakhir_dikonfirmasi: null,
        prediksi: best.label, confidence: best.conf, lama_stabil: P.stabil_kata_kali });
      this.kunciHuruf = true;   // pose akhir kata jangan dibaca sebagai huruf
    } else {
      Object.assign(wm, { mode: "alfabet", terakhir_dikonfirmasi: null,
        prediksi: best.label, confidence: Math.max(best.conf, P.ambang_huruf), lama_stabil: P.stabil_huruf_detik });
      this.kunciHuruf = true;
    }
    this.tampil = { label: best.label, conf: best.conf, sampai: t + 1.5 };
    this.pesanTahan = null;
  }

  persepsiKata(raw, tangan, t) {
    const wm = this.wm;
    const K = KEPEKAAN_KATA[this.kepekaan] || KEPEKAAN_KATA.seimbang;
    wm.prediksi = null; wm.confidence = 0; wm.lama_stabil = 0;
    if (!this.model.kata) return;
    // energi gerak sesaat dari ~0.3 detik terakhir
    this.riwayatPendek.push([t, raw]);
    while (this.riwayatPendek.length && t - this.riwayatPendek[0][0] > PRA_REKAM_DETIK) this.riwayatPendek.shift();
    const e = tangan ? energiGerak(this.riwayatPendek) : 0;
    this.energi = e;
    this.catatRiwayat(raw, tangan, t);
    const seg = this.seg;

    if (seg.tahap === "tenang") {
      // habis menilai gerakan yang terpotong batas waktu: tunggu tangan tenang/turun dulu
      if (!tangan || e < ENERGI_DIAM) seg.tahap = "siap";
      else { wm.status = "Turunkan atau diamkan tangan sebentar…"; return; }
    }
    if (seg.tahap === "siap") {
      if (tangan && e >= OPSI_SEGMEN.energiMulai) {
        Object.assign(seg, { tahap: "rekam", frames: [...this.riwayatPendek], t0: this.riwayatPendek[0][0], tDiam: null, tGerakAkhir: t });
        wm.status = "Merekam gerakan…";
        return;
      }
      if (tangan && this.kataStatis(t, K)) return;
      wm.status = this.pesanTahan && t < this.pesanTahan[1] ? this.pesanTahan[0]
        : tangan ? "Siap. Lakukan isyarat kata." : "Tunjukkan tangan ke kamera";
      return;
    }
    // tahap rekam
    seg.frames.push([t, raw]);
    let selesai = null;
    if (!tangan) { if (wm.jeda >= TANGAN_HILANG_DETIK) selesai = "tangan turun"; }
    else if (e < ENERGI_DIAM) {
      seg.tDiam = seg.tDiam ?? t;
      if (t - seg.tDiam >= K.diamDetik) selesai = "tangan berhenti";
    } else { seg.tDiam = null; seg.tGerakAkhir = t; }
    if (!selesai && t - seg.t0 >= MAKS_SEGMEN_DETIK) selesai = "batas waktu";
    if (!selesai) {
      wm.status = seg.tDiam !== null ? "Menunggu gerakan selesai…" : `Merekam gerakan… ${(t - seg.t0).toFixed(1)} dtk`;
      return;
    }
    this.nilaiSegmen(seg, t, selesai, K);
  }

  /** Simpan ~3,5 dtk terakhir selama tangan terlihat (untuk menilai kata dengan konteks pose awal/akhir). */
  catatRiwayat(raw, tangan, t) {
    if (!tangan && this.wm.jeda >= TANGAN_HILANG_DETIK) {
      // tangan turun tanpa gerakan besar: nilai seluruh isyarat yang tadi ditahan (kata dengan gerak sangat kecil)
      if (OPSI_SEGMEN.akhirTurun && this.riwayatPanjang.length && this.seg.tahap === "siap") this.kataStatis(t, KEPEKAAN_KATA[this.kepekaan] || KEPEKAAN_KATA.seimbang, true);
      this.riwayatPanjang = []; this.statisDicoba = false; return;
    }
    this.riwayatPanjang.push([t, raw]);
    while (this.riwayatPanjang.length && t - this.riwayatPanjang[0][0] > RIWAYAT_DETIK) this.riwayatPanjang.shift();
  }

  /** Nilai beberapa potongan gerakan dengan model kata, ambil yang paling meyakinkan. */
  kandidatKata(daftar) {
    let best = null; const semua = [];
    for (const fr of daftar) {
      if (!fr || fr.length < 4) continue;
      const f = fiturSekuens(fr.map(([, r]) => r));
      if (!f) continue;
      const [label, conf, top3] = this.model.kata.prediksi(f);
      const c = { label, conf, selisih: conf - (top3[1]?.[1] ?? 0), top3 };
      if (OPSI_SEGMEN.pilih === "conf" ? (!best || c.conf > best.conf) : (!best || c.conf + c.selisih > best.conf + best.selisih)) best = c;
      semua.push(c);
    }
    // potongan-potongan tidak sepakat -> syarat selisih dinaikkan
    if (best && OPSI_SEGMEN.sepakat && semua.some((c) => c.label !== best.label)) best = { ...best, selisih: best.selisih - OPSI_SEGMEN.sepakat };
    return best;
  }

  /** Kata yang hampir tanpa gerakan (bentuk tangan khas ditahan + gerak kecil). Dicoba sekali per kemunculan tangan. */
  kataStatis(t, K, turun = false) {
    if (this.statisDicoba || !this.model.kata) return false;
    const r = this.riwayatPanjang.filter(([, raw]) => adaTangan(raw));
    if (!r.length || r.at(-1)[0] - r[0][0] < (turun ? OPSI_SEGMEN.turunDetik : OPSI_SEGMEN.statisDetik)) return false;
    if (!turun && !OPSI_SEGMEN.statis) return false;
    this.statisDicoba = true;
    const best = this.kandidatKata(turun ? [r] : [r, r.filter(([tf]) => t - tf <= 1.5)]);
    if (!best || best.label.startsWith("_")) return false;
    const yakin = Math.max(OPSI_SEGMEN.statisYakin, K.yakin + OPSI_SEGMEN.statisTambah), selisih = Math.max(OPSI_SEGMEN.statisSelisih, K.selisih + OPSI_SEGMEN.statisTambah);
    if (best.conf < yakin || best.selisih < selisih) return false;
    // bentuk tangan yang lebih mirip huruf -> bukan kata
    if (this.model.alfabet) {
      const raw = r.at(-1)[1];
      const [, ch] = this.model.alfabet.prediksi(this.model.alfabet.fiturFrame(raw));
      if (ch > best.conf && !telapakTerbuka(raw)) return false;
    }
    this.terimaKata(best, t);
    return true;
  }

  terimaKata(best, t) {
    const wm = this.wm;
    this.top3 = best.top3;
    wm.terakhir_dikonfirmasi = null;
    wm.prediksi = best.label; wm.confidence = best.conf;
    wm.lama_stabil = this.kb.parameter.stabil_kata_kali;
    this.tampil = { label: best.label, conf: best.conf, sampai: t + 1.5 };
    this.pesanTahan = null;
  }

  /** Nilai satu gerakan utuh. Gerakan singkat tetap dinilai, tetapi harus lebih yakin;
   *  ditolak hanya bila gerakannya kecil DAN model tidak yakin. */
  nilaiSegmen(seg, t, alasan, K) {
    const wm = this.wm;
    const potong = seg.frames.filter(([tf]) => tf <= seg.tGerakAkhir + POTONG_EKOR_DETIK_());
    const durasiGerak = seg.tGerakAkhir - seg.t0;
    // konteks: pose yang ditahan sebelum gerakan (maks 1 dtk) + gerakan
    const konteks = this.riwayatPanjang.filter(([tf]) => tf >= seg.t0 - 1.0 && tf <= t);
    this.seg = { tahap: alasan === "batas waktu" ? "tenang" : "siap", frames: [], t0: 0, tDiam: null, tGerakAkhir: 0 };
    this.statisDicoba = true;   // pose akhir gerakan jangan dinilai lagi sebagai kata diam
    const tahan = (pesan) => { this.pesanTahan = [pesan, t + 1.8]; wm.status = pesan; };
    const best = this.kandidatKata([potong, OPSI_SEGMEN.utuh ? seg.frames : null, OPSI_SEGMEN.konteks ? konteks : null]);
    if (!best) { tahan("Tangan kurang terlihat, ulangi isyarat."); return; }
    const singkat = durasiGerak < K.minDurasi;
    const tambah = singkat ? OPSI_SEGMEN.singkatTambah : 0;
    this.top3 = best.top3;
    if (best.label.startsWith("_") || best.conf < K.yakin + tambah || best.selisih < K.selisih + tambah) {
      tahan(singkat ? "Gerakan kecil belum dikenali. Ulangi sedikit lebih jelas."
        : `Belum yakin (${best.label.startsWith("_") ? "gerakan lain" : `${best.label.replace(/_/g, " ")}? ${Math.round(best.conf * 100)}%`}). Ulangi lebih jelas.`);
      return;
    }
    // kata yang sama persis dalam JEDA_KATA_SAMA detik = sisa gerakan yang sama, bukan kata baru
    if (best.label === this.kataAkhir && t - this.tKataAkhir < JEDA_KATA_SAMA) return;
    this.kataAkhir = best.label; this.tKataAkhir = t;
    this.terimaKata(best, t);
  }

  /** Paksa akhir kalimat (tombol Selesai / akhir video). */
  selesaikan(t = performance.now() / 1000) {
    if (this.wm.mode === "kata" && this.seg.tahap === "rekam" && this.model.kata) {
      // gerakan yang masih berlangsung di akhir video tetap dinilai
      this.nilaiSegmen(this.seg, t, "akhir", KEPEKAAN_KATA[this.kepekaan] || KEPEKAAN_KATA.seimbang);
      Object.assign(this.wm, { tangan_ada: true, jeda: 0 });
      this.catat(this.mesin.jalankan(this.wm), t);
    }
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
      mode_utama: this.modeUtama,
      tahap_kata: wm.mode === "kata" || this.modeUtama === "campuran" ? this.seg.tahap : null,
      kata_tampil: this.tampil && (wm.mode === "kata" || this.modeUtama === "campuran") && (this.tSekarang ?? 0) < this.tampil.sampai ? this.tampil : null,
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