// Port 1:1 dari core/kb.py + core/inference.py
// Sistem pakar: basis pengetahuan (kb/*.json) + forward chaining + penyusun kalimat.

export class BasisPengetahuan {
  constructor({ isyarat, aturan, kalimat, leksikon = "" }) {
    this.frames = {};
    for (const f of isyarat.isyarat) this.frames[f.id] = f;
    this.aturan = aturan.aturan;
    this.parameter = { ...aturan.parameter };
    this.aturanKalimat = kalimat.aturan;
    this.leksikon = new Set();
    for (let b of leksikon.split(/\r?\n/)) {
      b = b.trim().toLowerCase();
      if (b && !b.startsWith("#")) this.leksikon.add(b);
    }
    for (const f of Object.values(this.frames)) {
      if (f.tipe === "kata") f.teks.toLowerCase().split(/\s+/).forEach((w) => this.leksikon.add(w));
    }
  }

  static async muat(dasar = "kb/") {
    const ambil = async (n, json = true) => {
      const r = await fetch(dasar + n, { cache: "no-cache" });
      if (!r.ok) throw new Error(`Gagal memuat ${dasar}${n} (${r.status})`);
      return json ? r.json() : r.text();
    };
    const [isyarat, aturan, kalimat, leksikon] = await Promise.all([
      ambil("isyarat.json"), ambil("aturan.json"), ambil("aturan_kalimat.json"),
      ambil("leksikon.txt", false).catch(() => ""),
    ]);
    return new BasisPengetahuan({ isyarat, aturan, kalimat, leksikon });
  }

  frame(id) { return id ? this.frames[id] || null : null; }
  daftar(tipe = null) { return Object.values(this.frames).filter((f) => !tipe || f.tipe === tipe); }
}

export function memoriAwal(mode = "alfabet") {
  return {
    mode, tangan_ada: false, prediksi: null, confidence: 0, lama_stabil: 0, jeda: 0,
    terakhir_dikonfirmasi: null, isyarat_baru: null, buffer_huruf: "", daftar_kata: [],
    kata_ejaan: null, saran_koreksi: null, kalimat: "", kalimat_final: false,
    riwayat: [], peringatan: [], saran: null, status: "", reset_stabil: false,
  };
}

const ada = (v) => v !== null && v !== undefined && v !== "" && v !== false && !(Array.isArray(v) && v.length === 0);

export function levenshtein(a, b) {
  if (a.length < b.length) [a, b] = [b, a];
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0)));
    }
    prev = cur;
  }
  return prev[prev.length - 1];
}

const OP = {
  "==": (a, b) => a === b, "!=": (a, b) => a !== b,
  ">": (a, b) => a > b, ">=": (a, b) => a >= b, "<": (a, b) => a < b, "<=": (a, b) => a <= b,
};
const fmt = (pesan, obj) => pesan.replace(/\{(\w+)\}/g, (m, k) => (obj && k in obj ? obj[k] : m));
const nilaiTeks = (v) => (typeof v === "string" ? `'${v}'` : JSON.stringify(v));

export class MesinInferensi {
  constructor(kb, maksSiklus = 50) {
    this.kb = kb;
    this.maksSiklus = maksSiklus;
    this.penyusun = new PenyusunKalimat(kb);
    this.aturan = [...kb.aturan].sort((a, b) => (b.prioritas || 0) - (a.prioritas || 0));
  }

  nilaiKondisi(k, wm) {
    if ("slot" in k) {
      const f = this.kb.frame(wm[k.dari]);
      return f ? f[k.slot] ?? null : null;
    }
    return wm[k.fakta] ?? null;
  }

  cocokKondisi(k, wm) {
    const v = this.nilaiKondisi(k, wm);
    const op = k.op;
    if (op === "ada") return ada(v);
    if (op === "tidak_ada") return !ada(v);
    if (op === "tidak_di_leksikon") return ada(v) && !this.kb.leksikon.has(String(v).toLowerCase());
    if (op === "di_leksikon") return ada(v) && this.kb.leksikon.has(String(v).toLowerCase());
    let target;
    if ("nilai_param" in k) target = this.kb.parameter[k.nilai_param];
    else if ("nilai_fakta" in k) target = wm[k.nilai_fakta] ?? null;
    else target = k.nilai ?? null;
    if (op === "in" || op === "not_in") {
      const h = (target || []).includes(v);
      return op === "in" ? h : !h;
    }
    if (op === "==" || op === "!=") return OP[op](v, target);
    if (v === null || target === null) return false;
    return OP[op](v, target);
  }

  cocok(r, wm) { return r.jika.every((k) => this.cocokKondisi(k, wm)); }

  /** Forward chaining sampai tidak ada aturan baru yang cocok. */
  jalankan(wm) {
    const jejak = [];
    const sudah = new Set();
    for (let s = 0; s < this.maksSiklus; s++) {
      const konflik = this.aturan.filter((r) => !sudah.has(r.id) && this.cocok(r, wm));
      if (!konflik.length) break;
      const r = konflik[0];
      sudah.add(r.id);
      let catatan = [];
      for (const a of r.maka) catatan = catatan.concat(this.aksi(a, wm) || []);
      jejak.push({ aturan: r.id, nama: r.nama, penjelasan: r.penjelasan || "", detail: catatan, konflik: konflik.map((x) => x.id) });
    }
    return jejak;
  }

  aksi(a, wm) {
    const frame = this.kb.frame(wm.isyarat_baru);
    switch (a.aksi) {
      case "set":
        wm[a.fakta] = a.nilai ?? null;
        return [`${a.fakta} = ${nilaiTeks(a.nilai ?? null)}`];
      case "konfirmasi_isyarat":
        wm.isyarat_baru = wm.prediksi;
        wm.terakhir_dikonfirmasi = wm.prediksi;
        wm.reset_stabil = true;
        return [`isyarat '${wm.prediksi}' dikonfirmasi (conf=${wm.confidence.toFixed(2)})`];
      case "tambah_huruf":
        if (wm.kalimat_final) this.mulaiKalimatBaru(wm);
        wm.buffer_huruf += frame.teks.toUpperCase();
        wm.kata_ejaan = null; wm.saran_koreksi = null;
        return [`ejaan sekarang: ${wm.buffer_huruf}`];
      case "tambah_kata":
        this.tambahToken(wm, { id: frame.id, teks: frame.teks, kelas_kata: frame.kelas_kata ?? null, kategori: frame.kategori ?? null });
        return [`daftar kata: ${wm.daftar_kata.map((t) => t.id).join(", ")}`];
      case "bentuk_kata_ejaan": {
        const kata = wm.buffer_huruf;
        const dikenal = this.kb.leksikon.has(kata.toLowerCase());
        const teks = dikenal ? kata.toLowerCase() : kata.charAt(0).toUpperCase() + kata.slice(1).toLowerCase();
        this.tambahToken(wm, { id: "EJAAN", teks, kelas_kata: dikenal ? "kata_eja" : "nama_diri", kategori: "ejaan" });
        wm.buffer_huruf = ""; wm.kata_ejaan = kata;
        return [`ejaan '${kata}' menjadi kata`];
      }
      case "saran_koreksi": {
        const kata = wm.kata_ejaan.toLowerCase();
        wm.kata_ejaan = null;
        let terbaik = null; let jarak = 99;
        for (const w of this.kb.leksikon) {
          const d = levenshtein(kata, w);
          if (d < jarak || (d === jarak && w < terbaik)) { jarak = d; terbaik = w; }
        }
        if (terbaik && jarak <= Math.max(1, Math.floor(kata.length / 3))) {
          wm.saran_koreksi = { asli: kata, saran: terbaik, jarak };
          return [`mungkin maksudnya '${terbaik}' (jarak ${jarak})`];
        }
        wm.saran_koreksi = null;
        return ["tidak ada kata mirip; dianggap nama diri"];
      }
      case "peringatan": {
        const pesan = fmt(a.pesan, frame || {});
        wm.peringatan = [...wm.peringatan, pesan].slice(-5);
        return [pesan];
      }
      case "saran_respon":
        wm.saran = frame.saran_respon ?? null;
        return [`saran: ${wm.saran}`];
      case "susun_kalimat": {
        const [kalimat, j] = this.penyusun.susun(wm.daftar_kata);
        wm.kalimat = kalimat; wm.kalimat_final = true;
        return [...j.map((x) => `${x.aturan}: ${x.nama}`), `kalimat: ${kalimat}`];
      }
      default:
        throw new Error(`Aksi tidak dikenal: ${a.aksi}`);
    }
  }

  mulaiKalimatBaru(wm) {
    if (wm.kalimat) wm.riwayat = [...wm.riwayat, wm.kalimat].slice(-20);
    wm.daftar_kata = []; wm.kalimat = ""; wm.kalimat_final = false;
  }

  tambahToken(wm, token) {
    if (wm.kalimat_final) this.mulaiKalimatBaru(wm);
    wm.daftar_kata = [...wm.daftar_kata, token];
  }
}

export class PenyusunKalimat {
  constructor(kb) { this.kb = kb; this.aturan = kb.aturanKalimat; }

  static cocokElemen(el, tok) {
    if (el === "?") return true;
    if (el.startsWith("@")) return tok.kelas_kata === el.slice(1);
    if (el.startsWith("#")) return tok.kategori === el.slice(1);
    return tok.id === el;
  }

  cocokPenuh(pola, tokens) {
    const rek = (i, j) => {
      if (i === pola.length) return j === tokens.length ? [] : null;
      if (pola[i] === "*") {
        for (let k = j + 1; k <= tokens.length; k++) {
          const sisa = rek(i + 1, k);
          if (sisa !== null) return [tokens.slice(j, k), ...sisa];
        }
        return null;
      }
      if (j < tokens.length && PenyusunKalimat.cocokElemen(pola[i], tokens[j])) {
        const sisa = rek(i + 1, j + 1);
        if (sisa !== null) return [[tokens[j]], ...sisa];
      }
      return null;
    };
    return rek(0, 0);
  }

  cariSub(pola, tokens) {
    for (let s = 0; s <= tokens.length - pola.length; s++) {
      if (pola.every((p, i) => PenyusunKalimat.cocokElemen(p, tokens[s + i]))) return s;
    }
    return null;
  }

  static teks(toks) { return toks.map((t) => t.teks).join(" "); }

  susun(tokensAsli) {
    let tokens = tokensAsli.map((t) => ({ ...t }));
    const jejak = [];
    if (!tokens.length) return ["", jejak];
    const jenis = (j) => this.aturan.filter((a) => a.jenis === j);

    for (const r of jenis("gabung")) {
      let s;
      while ((s = this.cariSub(r.pola, tokens)) !== null) {
        const bagian = tokens.slice(s, s + r.pola.length);
        let teks = r.teks;
        bagian.forEach((t, i) => { teks = teks.split(`{${i + 1}}`).join(t.teks); });
        const baru = { id: bagian.map((t) => t.id).join("_"), teks, kelas_kata: r.kelas_kata ?? null, kategori: bagian[0].kategori ?? null };
        tokens.splice(s, bagian.length, baru);
        jejak.push({ aturan: r.id, nama: r.nama });
      }
    }

    for (const r of jenis("pola_kalimat")) {
      const tangkap = this.cocokPenuh(r.pola, tokens);
      if (tangkap !== null) {
        let kal = r.kalimat;
        tangkap.forEach((toks, i) => { kal = kal.split(`{${i + 1}}`).join(PenyusunKalimat.teks(toks)); });
        jejak.push({ aturan: r.id, nama: r.nama });
        return [kal, jejak];
      }
    }

    for (let n = 0; n < 20; n++) {
      let berubah = false;
      for (const r of jenis("tukar")) {
        const s = this.cariSub(r.pola, tokens);
        if (s !== null) {
          const bagian = tokens.slice(s, s + r.pola.length);
          tokens.splice(s, bagian.length, ...r.urutan_baru.map((i) => bagian[i - 1]));
          jejak.push({ aturan: r.id, nama: r.nama });
          berubah = true;
        }
      }
      if (!berubah) break;
    }

    let kal = PenyusunKalimat.teks(tokens).trim();
    kal = kal.charAt(0).toUpperCase() + kal.slice(1);
    for (const r of jenis("tanda_baca")) {
      if (r.syarat === "*" || tokens.some((t) => PenyusunKalimat.cocokElemen(r.syarat, t))) {
        kal += r.tanda;
        jejak.push({ aturan: r.id, nama: r.nama });
        break;
      }
    }
    return [kal, jejak];
  }
}
