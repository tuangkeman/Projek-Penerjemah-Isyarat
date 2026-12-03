// Penyimpanan sampel rekaman di browser (IndexedDB) + ekspor ke struktur folder dataset
// yang SAMA dengan scripts/rekam_data.py:  data/rekaman/<huruf|kata|huruf_gerak>/<LABEL>/<nama>_NNNN.npy
// File .npy berisi float32 (2,21,3) untuk huruf atau (T,2,21,3) untuk kata & huruf_gerak, NaN = tangan tidak ada.

import { datarKeRaw, rawKeDatar } from "./fitur.js";

const DB = "penerjemah-isyarat";
const STORE = "sampel";

function bukaDB() {
  return new Promise((ok, gagal) => {
    if (!("indexedDB" in window)) return gagal(new Error("IndexedDB tidak tersedia"));
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => {
      const s = r.result.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
      s.createIndex("tipe", "tipe");
    };
    r.onsuccess = () => ok(r.result);
    r.onerror = () => gagal(r.error);
  });
}

async function tx(mode, fn) {
  const db = await bukaDB();
  return new Promise((ok, gagal) => {
    const t = db.transaction(STORE, mode);
    const hasil = fn(t.objectStore(STORE));
    t.oncomplete = () => ok(hasil?.result ?? hasil);
    t.onerror = () => gagal(t.error);
  });
}

export const Gudang = {
  /** tipe "huruf": frames = [raw]; tipe "kata": frames = [raw, raw, ...] */
  /** tipe "huruf_gerak": klip huruf (mis. R jentik, J, Z), durasi = lama klip dalam detik */
  async simpan({ tipe, label, nama, frames, durasi = null }) {
    const data = new Float32Array(frames.length * 126);
    frames.forEach((r, i) => data.set(rawKeDatar(r), i * 126));
    return tx("readwrite", (s) => s.add({ tipe, label, nama, waktu: Date.now(), n: frames.length, durasi, data: data.buffer }));
  },
  async semua(tipe = null) {
    const db = await bukaDB();
    return new Promise((ok, gagal) => {
      const s = db.transaction(STORE).objectStore(STORE);
      const r = tipe ? s.index("tipe").getAll(tipe) : s.getAll();
      r.onsuccess = () => ok(r.result);
      r.onerror = () => gagal(r.error);
    });
  },
  async hapusLabel(tipe, label) {
    const semua = await this.semua(tipe);
    await tx("readwrite", (s) => semua.filter((x) => x.label === label).forEach((x) => s.delete(x.id)));
  },
  async hapusTerakhir(tipe, label) {
    const semua = (await this.semua(tipe)).filter((x) => x.label === label);
    if (semua.length) await tx("readwrite", (s) => s.delete(semua[semua.length - 1].id));
  },
  async kosongkan() { await tx("readwrite", (s) => s.clear()); },
};

/** Item IndexedDB -> sampel siap latih {label, raw} atau {label, seq}. */
export function keSampel(item) {
  const a = new Float32Array(item.data);
  const frames = [];
  for (let i = 0; i < item.n; i++) frames.push(datarKeRaw(a, i * 126));
  const ext = !!item.ext;   // sampel dari dataset publik (file ext_*.npy)
  return item.tipe === "huruf" ? { label: item.label, raw: frames[0], ext } : { label: item.label, seq: frames, ext };
}

/** Buat file .npy (format NumPy v1.0) dari Float32Array + shape. */
export function buatNpy(data, shape) {
  const dict = `{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
  const pre = 10;
  let hlen = dict.length + 1;
  const pad = (64 - ((pre + hlen) % 64)) % 64;
  hlen += pad;
  const header = dict + " ".repeat(pad) + "\n";
  const buf = new Uint8Array(pre + hlen + data.byteLength);
  buf.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, hlen & 0xff, hlen >> 8]);
  for (let i = 0; i < header.length; i++) buf[pre + i] = header.charCodeAt(i);
  buf.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), pre + hlen);
  return buf;
}

// ---- ZIP sederhana (tanpa kompresi) ----
const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(u8) {
  let c = 0xffffffff;
  for (let i = 0; i < u8.length; i++) c = CRC[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function buatZip(files) {
  const enc = new TextEncoder();
  const lokal = [];
  const pusat = [];
  let offset = 0;
  const d = new Date();
  const waktu = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
  const tanggal = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  for (const { nama, isi } of files) {
    const n = enc.encode(nama);
    const crc = crc32(isi);
    const h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true);
    h.setUint16(10, waktu, true); h.setUint16(12, tanggal, true);
    h.setUint32(14, crc, true); h.setUint32(18, isi.length, true); h.setUint32(22, isi.length, true);
    h.setUint16(26, n.length, true);
    lokal.push(new Uint8Array(h.buffer), n, isi);
    const c = new DataView(new ArrayBuffer(46));
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(8, 0x0800, true);
    c.setUint16(12, waktu, true); c.setUint16(14, tanggal, true);
    c.setUint32(16, crc, true); c.setUint32(20, isi.length, true); c.setUint32(24, isi.length, true);
    c.setUint16(28, n.length, true); c.setUint32(42, offset, true);
    pusat.push(new Uint8Array(c.buffer), n);
    offset += 30 + n.length + isi.length;
  }
  const ukPusat = pusat.reduce((s, p) => s + p.length, 0);
  const e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true);
  e.setUint32(12, ukPusat, true); e.setUint32(16, offset, true);
  return new Blob([...lokal, ...pusat, new Uint8Array(e.buffer)], { type: "application/zip" });
}

/** Semua rekaman -> Blob zip berisi data/rekaman/<tipe>/<LABEL>/<nama>_web_NNNN.npy */
export async function eksporZip() {
  const semua = await Gudang.semua();
  const hitung = {};
  const files = semua.map((it) => {
    const kunci = `${it.tipe}/${it.label}/${it.nama}`;
    hitung[kunci] = (hitung[kunci] || 0) + 1;
    const shape = it.tipe === "huruf" ? [2, 21, 3] : [it.n, 2, 21, 3];
    const nama = `data/rekaman/${it.tipe}/${it.label}/${it.nama}_web_${String(hitung[kunci]).padStart(4, "0")}.npy`;
    return { nama, isi: buatNpy(new Float32Array(it.data), shape) };
  });
  return { blob: buatZip(files), jumlah: files.length };
}

export function unduh(blob, nama) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = nama;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
