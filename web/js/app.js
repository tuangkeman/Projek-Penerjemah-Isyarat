// Penerjemah Isyarat - aplikasi web (pengganti app.py Streamlit).
import { BasisPengetahuan } from "./inferensi.js";
import { Penerjemah, simulasi, energiGerak } from "./penerjemah.js";
import { ModelIsyarat, latihKNN, muatModelDariURL } from "./model.js";
import { Pelacak, Kamera, KUALITAS, kualitasOtomatis, gambarKerangka } from "./kamera.js";
import { Gudang, keSampel, eksporZip, unduh } from "./rekam.js";
import { adaTangan, jumlahTangan, fiturFrame, telapakTerbuka } from "./fitur.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const persen = (p) => `${Math.round(p * 100)}%`;
const label = (id) => (id === "_LAIN" ? "Gerakan lain" : String(id || "").replace(/_/g, " "));
<<<<<<< HEAD

export const VERSI_APP = "3 Des 2026 · Kata gerakan kecil (v9)";
=======
>>>>>>> 2883b48807ebc4f05d40ac546c78b6985b087713

// ---------------- pengaturan ----------------
const BAWAAN = {
  kualitas: "otomatis", kerangka: true, halus: true, hematDaya: true, tema: "otomatis", teks: "1",
  kontras: false, suara: true, getar: true, mode: "alfabet", modelAlfabet: "otomatis", modelKata: "otomatis", param: {}, kepekaanKata: "seimbang", keseimbangan: "seimbang",
};
const atur = (() => {
  try { return { ...BAWAAN, ...JSON.parse(localStorage.getItem("isyarat.atur") || "{}") }; } catch { return { ...BAWAAN }; }
})();
const simpanAtur = () => { try { localStorage.setItem("isyarat.atur", JSON.stringify(atur)); } catch { /* mode privat */ } };

function terapkanTampilan() {
  const r = document.documentElement;
  if (atur.tema === "otomatis") delete r.dataset.tema; else r.dataset.tema = atur.tema;
  r.style.setProperty("--skala", atur.teks);
  if (atur.kontras) r.dataset.kontras = "tinggi"; else delete r.dataset.kontras;
}
terapkanTampilan();

// ---------------- toast ----------------
let tToast;
function toast(pesan, ms = 3200) {
  const el = $("#toast");
  el.textContent = pesan;
  el.hidden = false;
  clearTimeout(tToast);
  tToast = setTimeout(() => { el.hidden = true; }, ms);
}

// ---------------- state ----------------
const S = {
  kb: null, pen: null, pelacak: null, kamera: new Kamera($("#video")),
  model: { folder: { alfabet: null, kata: null }, pribadi: { alfabet: null, kata: null }, berkas: { alfabet: null, kata: null } },
  aktif: { alfabet: null, kata: null, gerak: null },
  view: "terjemah", kameraDiinginkan: false, loopId: 0,
  ema: 0, tDeteksi: 0, fpsHitung: 0, fpsT: 0, fps: 0, tRender: 0, terucap: "", jumlahKonfirmasi: 0,
  rekam: null, rawTerakhir: null,
};

// ---------------- navigasi (hash) ----------------
const VIEWS = ["terjemah", "rekam", "berkas", "pengetahuan", "tentang"];
function tampilkanView() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "terjemah";
  S.view = v;
  $$(".view").forEach((s) => { s.hidden = s.dataset.view !== v; });
  $$("[data-tab]").forEach((a) => { if (a.dataset.tab === v) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  const slot = v === "rekam" ? $("#slotRekam") : $("#slotTerjemah");
  if ($("#panggung").parentElement !== slot) slot.appendChild($("#panggung"));
  if (v === "terjemah" || v === "rekam") {
    if (S.kameraDiinginkan && !S.kamera.aktif) mulaiKamera();
  } else if (S.kamera.aktif) {
    hentikanKamera(true);
  }
  if (v === "rekam") renderDataset();
  if (v === "tentang") renderTentang();
  if (v !== "rekam") hentikanRekam();
}
window.addEventListener("hashchange", tampilkanView);

// ---------------- model ----------------
function pilihModel(tipe) {
  const pref = tipe === "alfabet" ? atur.modelAlfabet : atur.modelKata;
  const M = S.model;
  if (pref !== "otomatis" && M[pref]?.[tipe]) return M[pref][tipe];
  return M.berkas[tipe] || M.folder[tipe] || M.pribadi[tipe] || null;
}
function aktifkanModel() {
  for (const g of Object.values(S.model)) { lengkapiKB(g.alfabet); lengkapiKB(g.kata); }
  S.aktif.alfabet = pilihModel("alfabet");
  S.aktif.kata = pilihModel("kata");
  S.aktif.gerak = S.model.pribadi.gerak || null;
  if (S.pen) S.pen.model = S.aktif;
  const a = S.aktif.alfabet; const k = S.aktif.kata;
  const el = $("#statusModel");
  const n = (a ? 1 : 0) + (k ? 1 : 0);
  el.className = `pil ${n === 2 ? "ok" : n ? "" : "peringatan"}`;
  el.textContent = n === 2 ? "Model siap" : n ? `Model ${a ? "alfabet" : "kata"} siap` : "Belum ada model";
  el.title = `Alfabet: ${namaModel(a)} | Kata: ${namaModel(k)}${S.aktif.gerak ? ` | Huruf bergerak: ${S.aktif.gerak.kelas.filter((x) => !x.startsWith("_")).join(", ")}` : ""}`;
  ["Alfabet", "Kata"].forEach((T) => {
    const tipe = T.toLowerCase();
    const sel = $(`#aModel${T}`);
    const pil = [["otomatis", "Otomatis"], ["folder", "Folder models/"], ["pribadi", "Rekaman (browser + data/rekaman)"], ["berkas", "File yang dimuat"]];
    sel.innerHTML = pil.map(([v, t]) => `<option value="${v}" ${atur[`model${T}`] === v ? "selected" : ""} ${v !== "otomatis" && !S.model[v][tipe] ? "disabled" : ""}>${t}${v !== "otomatis" && !S.model[v][tipe] ? " (tidak ada)" : ""}</option>`).join("");
  });
  perbaruiSampul();
}
const namaModel = (m) => (m ? `${m.algoritma} · ${m.kelas.filter((k) => !k.startsWith("_")).length} label · ${m.sumber === "pribadi" ? "dari rekaman (browser + data/rekaman)" : m.sumber}` : "belum tersedia");

/** Sampel dari folder data/rekaman (dibaca jalankan_web.py menjadi data/rekaman/rekaman_web.json). */
async function muatRekamanFolder() {
  S.rekamanFolder = { huruf: [], kata: [], huruf_gerak: [] };
  try {
    const r = await fetch("data/rekaman/rekaman_web.json", { cache: "no-cache" });
    if (!r.ok) return;
    const d = await r.json();
    for (const t of ["huruf", "kata", "huruf_gerak"]) {
      S.rekamanFolder[t] = (d[t] || []).map((x) => {
        const bin = atob(x.b64);
        const u8 = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
        return { tipe: t, label: x.label, n: x.n, data: u8.buffer, folder: true, ext: !!x.ext };
      });
    }
  } catch (e) { console.warn("[rekaman folder]", e); }
}

/** Label model yang belum ada di kb/isyarat.json dibuatkan frame otomatis supaya bisa dikonfirmasi. */
function lengkapiKB(model) {
  if (!model || !S.kb) return;
  for (const id of model.kelas) {
    if (S.kb.frames[id] || id.startsWith("_")) continue;
    const teks = id.toLowerCase().replace(/_/g, " ");
    S.kb.frames[id] = { id, tipe: model.tipe === "alfabet" ? "huruf" : "kata", teks, kelas_kata: null, kategori: "umum", otomatis: true };
    if (model.tipe === "kata") teks.split(/\s+/).forEach((w) => S.kb.leksikon.add(w));
  }
}

/** Label rekaman "kata" yang sebenarnya huruf (mis. R, J, Z) = huruf bergerak. */
const hurufGerak = (lbl) => S.kb?.frame(lbl)?.tipe === "huruf";

<<<<<<< HEAD
/** Semua klip huruf: tipe "Huruf (klip gerak)" (folder huruf_gerak) + rekaman lama tipe Kata berlabel huruf.
 *  Dipisah jadi klip yang benar-benar bergerak (R jentik, J, Z) dan klip yang tangannya diam. */
async function klipHuruf() {
  const items = [
    ...(await Gudang.semua("huruf_gerak").catch(() => [])), ...(S.rekamanFolder?.huruf_gerak || []),
    ...[...(await Gudang.semua("kata").catch(() => [])), ...(S.rekamanFolder?.kata || [])].filter((i) => hurufGerak(i.label)),
  ];
  const ambang = (S.kb?.parameter.ambang_gerak ?? 4) * 1.25;
  const gerak = []; const diam = [];
  for (const it of items) {
    const smp = keSampel(it);
    (klipBergerak(smp.seq, it.durasi || 2) >= ambang ? gerak : diam).push(smp);
  }
  return { gerak, diam };
}

/** Energi gerak terbesar dalam jendela 8 frame di sepanjang klip (skala sama dengan deteksi langsung). */
function klipBergerak(seq, durasi = 2) {
  const dt = durasi / Math.max(seq.length, 1);
  const buf = seq.map((r, i) => [i * dt, r]);
  let maks = 0;
  for (let i = 0; i + 4 <= buf.length; i += 2) maks = Math.max(maks, energiGerak(buf.slice(i, i + 8)));
  return maks;
}

/** Pose diam dari klip huruf yang tidak bergerak: maks 6 frame per klip ikut melatih model pose. */
function framesDariKlip(smp) {
  const ada = smp.seq.filter(adaTangan);
  const n = Math.min(6, ada.length);
  return Array.from({ length: n }, (_, i) => ({ label: smp.label, raw: ada[Math.floor(((i + 0.5) * ada.length) / n)], ext: smp.ext }));
}

/** Model huruf bergerak dari klip huruf yang bergerak. Dipakai di mode Alfabet saat tangan bergerak. */
async function latihGerak() {
  const { gerak } = await klipHuruf();
  S.model.pribadi.gerak = gerak.length >= 3 ? latihKNN("kata", gerak) : null;
=======
/** Model huruf bergerak: dari rekaman tipe Kata berlabel huruf (R, J, Z, ...). Dipakai di mode Alfabet. */
async function latihGerak() {
  const items = [...(await Gudang.semua("kata").catch(() => [])), ...(S.rekamanFolder?.kata || [])].filter((i) => hurufGerak(i.label));
  S.model.pribadi.gerak = items.length >= 3 ? latihKNN("kata", items.map(keSampel)) : null;
>>>>>>> 2883b48807ebc4f05d40ac546c78b6985b087713
  S.aktif.gerak = S.model.pribadi.gerak;
  return S.model.pribadi.gerak;
}

async function latihPribadi(tipe, diam = false) {
  const t = tipe === "alfabet" ? "huruf" : "kata";
  let items = [...(await Gudang.semua(t).catch(() => [])), ...(S.rekamanFolder?.[t] || [])];
<<<<<<< HEAD
  let tambahan = [];   // pose dari klip huruf yang diam
=======
>>>>>>> 2883b48807ebc4f05d40ac546c78b6985b087713
  if (tipe === "alfabet") {
    // Huruf yang sudah direkam sebagai gerakan (tipe Kata, mis. R) tidak dipakai lagi sebagai pose diam,
    // karena 1 frame dari tengah gerakan bisa mirip huruf lain (R jentikan terlihat seperti C).
    const gerakLabel = new Set((await latihGerak())?.kelas || []);
    const sebelum = items.length;
    items = items.filter((i) => !gerakLabel.has(i.label));
<<<<<<< HEAD
    tambahan = (await klipHuruf()).diam.filter((s) => !gerakLabel.has(s.label)).flatMap(framesDariKlip);
=======
>>>>>>> 2883b48807ebc4f05d40ac546c78b6985b087713
    if (!diam && items.length < sebelum) toast(`Rekaman diam untuk ${[...gerakLabel].filter((k) => !k.startsWith("_")).join(", ")} diabaikan karena sudah ada versi gerakannya.`, 5000);
  }
  if (tipe === "kata") {
    const g = await latihGerak();
    if (g && !diam) {
      await latihPribadi("alfabet", true);   // buang pose diam huruf yang kini punya versi gerakan
      toast(`Huruf bergerak siap: ${g.kelas.filter((k) => !k.startsWith("_")).join(", ")} (dipakai di mode Alfabet).`, 5000);
    }
    items = items.filter((i) => !hurufGerak(i.label));
  }
<<<<<<< HEAD
  const label = new Set([...items.map((i) => i.label), ...tambahan.map((s) => s.label)]);
  if (items.length + tambahan.length < 3) {
=======
  const label = new Set(items.map((i) => i.label));
  if (items.length < 3) {
>>>>>>> 2883b48807ebc4f05d40ac546c78b6985b087713
    S.model.pribadi[tipe] = null;
    aktifkanModel();
    if (!diam) toast(`Belum cukup sampel ${t}. Rekam minimal 3 sampel (disarankan 15+ per label).`, 6000);
    return null;
  }
  const t0 = performance.now();
  const m = latihKNN(tipe, [...items.map(keSampel), ...tambahan]);
  S.model.pribadi[tipe] = m;
  lengkapiKB(m);
  aktifkanModel();
  if (!diam && label.size === 1) toast(`Model ${tipe} dilatih dengan 1 label (${[...label][0]}): isyarat dikenali bila mirip rekaman. Tambah label lain agar lebih akurat.`, 6000);
  else if (!diam) toast(`Model ${tipe} dilatih: ${items.length} sampel, ${label.size} label (${Math.round(performance.now() - t0)} ms). Pilih mode ${tipe === "alfabet" ? "Alfabet" : "Kata"} di tab Terjemah.`, 5000);
  return m;
}

// ---------------- kamera & loop ----------------
async function siapkanPelacak() {
  if (S.pelacak) return S.pelacak;
  const p = new Pelacak();
  $("#progresMuat").hidden = false;
  try {
    await p.siapkan((msg) => { $("#sampulTeks").textContent = msg; });
  } finally {
    $("#progresMuat").hidden = true;
  }
  $("#sampulTeks").textContent = "Mesin siap. Semua diproses di perangkatmu, video tidak dikirim ke mana pun.";
  S.pelacak = p;
  return p;
}

async function mulaiKamera() {
  if (S.view !== "terjemah" && S.view !== "rekam") location.hash = "#terjemah";
  const btn = $("#btnMulai");
  btn.disabled = true;
  try {
    await siapkanPelacak();
    $("#sampulTeks").textContent = "Meminta izin kamera…";
    const q = atur.kualitas === "otomatis" ? kualitasOtomatis() : atur.kualitas;
    const info = await S.kamera.mulai(q);
    S.kameraDiinginkan = true;
    $("#layar").style.setProperty("--ar", `${info.lebar} / ${info.tinggi}`);
    $("#layar").classList.toggle("cermin", info.hadap === "user");
    $("#sampul").hidden = true;
    $("#layar").classList.remove("mati");
    $(".hud").hidden = false;
    $("#teksLangsung").hidden = false;
    $("#chipLive").classList.add("live");
    $("#chipLive span").textContent = "Langsung";
    $("#btnKamera span").textContent = "Hentikan";
    $("#btnBalik").hidden = (await Kamera.jumlahKamera()) < 2;
    S.pelacak.resetHalus();
    S.ema = 0; S.nDeteksi = 0;
    infoChip();
    const id = ++S.loopId;
    jadwal(id);
  } catch (e) {
    console.error(e);
    $("#sampulTeks").textContent = e.message || String(e);
    toast(e.message || "Kamera gagal dibuka.", 5000);
  } finally {
    btn.disabled = false;
  }
}

function hentikanKamera(sementara = false) {
  S.loopId++;
  S.kamera.berhenti();
  if (!sementara) S.kameraDiinginkan = false;
  $("#sampul").hidden = false;
  $("#layar").classList.add("mati");
  $(".hud").hidden = true;
  $("#teksLangsung").hidden = true;
  $("#chipLive").classList.remove("live");
  $("#chipLive span").textContent = "Kamera mati";
  $("#chipInfo").hidden = true;
  $("#chipTangan").hidden = true;
  $("#btnKamera span").textContent = "Mulai kamera";
  $("#sampulTeks").textContent = "Kamera dimatikan. Tekan tombol untuk mulai lagi.";
  gambarKerangka($("#kanvas"), null);
  hentikanRekam();
}

function infoChip() {
  const i = S.kamera.info();
  const el = $("#chipInfo");
  el.hidden = false;
  el.textContent = `${i.tinggi}p · ${S.fps || "–"} fps · ${S.pelacak?.delegate || ""}${S.ema ? ` · ${Math.round(S.ema)} ms` : ""}`;
}

function jadwal(id) {
  const v = $("#video");
  const cb = (now) => {
    if (id !== S.loopId) return;
    try { langkahLoop(now); } catch (e) { console.error(e); }
    jadwal(id);
  };
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(cb); else requestAnimationFrame(cb);
}

let waktuVideoTerakhir = -1;
function langkahLoop() {
  const v = $("#video");
  if (document.hidden || !S.kamera.aktif || v.readyState < 2 || S.sibuk) return;
  if (v.currentTime === waktuVideoTerakhir) return;
  waktuVideoTerakhir = v.currentTime;
  const t0 = performance.now();
  // Hemat daya: maks ~30 deteksi/detik, dan beri jeda 25% bila perangkat lambat agar UI tetap lancar.
  if (atur.hematDaya && t0 - S.tDeteksi < Math.min(200, Math.max(30, S.ema * 1.25))) return;
  S.tDeteksi = t0;
  const raw = S.pelacak.deteksiVideo(v, t0, atur.halus);
  const dt = performance.now() - t0;
  S.nDeteksi = (S.nDeteksi || 0) + 1;
  if (S.nDeteksi > 5) S.ema = S.ema ? S.ema * 0.9 + Math.min(dt, 300) * 0.1 : Math.min(dt, 300); // abaikan pemanasan GPU
  S.rawTerakhir = raw;
  cekDelegate();
  S.fpsHitung++;
  if (t0 - S.fpsT > 1000) { S.fps = Math.round((S.fpsHitung * 1000) / (t0 - S.fpsT)); S.fpsHitung = 0; S.fpsT = t0; infoChip(); }

  gambarKerangka($("#kanvas"), atur.kerangka ? raw : null);
  const n = jumlahTangan(raw);
  $("#chipTangan").hidden = false;
  $("#chipTangan").textContent = n ? `${n} tangan` : "Tangan tidak terlihat";

  if (S.view === "rekam") { langkahRekam(raw, t0 / 1000); return; }
  const snap = S.pen.proses(raw, t0 / 1000);
  if (t0 - S.tRender > 90 || snap.kalimat_final) { S.tRender = t0; renderSnap(snap); }
}

// Sebagian perangkat tidak punya GPU sungguhan (WebGL diemulasi), di sana CPU jauh lebih cepat.
// Uji otomatis: bila GPU lambat, coba CPU; pakai yang lebih cepat.
function cekDelegate() {
  const pl = S.pelacak;
  if (S.uji === "selesai" || S.nDeteksi < 25) return;
  const ganti = async (d) => {
    S.sibuk = true;
    try { await pl.gantiDelegate(d); } catch (e) { console.warn("[delegate]", e); S.uji = "selesai"; }
    S.sibuk = false; S.nDeteksi = 0; S.ema = 0;
  };
  if (!S.uji && pl.delegate === "GPU" && S.ema > 60) { S.emaGPU = S.ema; S.uji = "cpu"; ganti("CPU"); }
  else if (S.uji === "cpu") {
    S.uji = "selesai";
    if (S.ema > S.emaGPU) ganti("GPU");
    console.info(`[delegate] GPU ${Math.round(S.emaGPU)} ms vs CPU ${Math.round(S.ema)} ms`);
  } else S.uji = "selesai";
}

/** Model untuk satu mode. Campuran butuh model alfabet (huruf) dan/atau kata. */
const modelMode = (mode) => (mode === "campuran" ? (S.aktif.alfabet || S.aktif.kata) : S.aktif[mode]);

// ---------------- render hasil ----------------
function renderSnap(snap) {
  const P = S.kb.parameter;
  const model = modelMode(snap.mode_utama || snap.mode);
  // teks langsung di atas video
  const cincin = $("#cincin");
  const besar = $("#prediksiBesar");
  const tampil = !snap.prediksi && snap.kata_tampil;
  const pred = snap.prediksi ? label(snap.prediksi) : tampil ? label(tampil.label) : "–";
  besar.textContent = pred;
  besar.classList.toggle("panjang", pred.length > 2);
  const target = snap.mode === "alfabet" ? P.stabil_huruf_detik : P.stabil_kata_kali;
  const p = snap.prediksi ? Math.min(1, snap.lama_stabil / target)
    : tampil ? 1 : snap.tahap_kata === "rekam" ? 0.5 : 0;
  cincin.style.setProperty("--p", Math.round(p * 100));
  let status;
  if (!model) status = `Model ${snap.mode} belum ada. Buka tab Rekam data untuk melatih.`;
  else if (tampil) status = `${persen(tampil.conf)} yakin · terkonfirmasi`;
  else if (snap.prediksi) status = `${persen(snap.confidence)} yakin${p >= 1 ? " · terkonfirmasi" : " · tahan…"}`;
  else status = snap.status || (snap.tangan_ada ? "Menganalisis isyarat…" : "Tunjukkan tangan ke kamera");
  $("#statusLangsung").textContent = status;
  $("#ejaanLangsung").textContent = snap.buffer_huruf || snap.glosa.slice(-4).map(label).join(" ") || "";

  // panel hasil
  const kal = $("#kalimat");
  const sementara = [...snap.daftar_kata, snap.buffer_huruf.toLowerCase()].filter(Boolean).join(" ");
  if (snap.kalimat) { kal.textContent = snap.kalimat; kal.classList.remove("kosong"); }
  else if (sementara) { kal.textContent = `${sementara}…`; kal.classList.remove("kosong"); }
  else { kal.textContent = "Belum ada terjemahan"; kal.classList.add("kosong"); }
  $("#petunjuk").textContent = snap.kalimat_final ? "Kalimat selesai. Isyarat berikutnya memulai kalimat baru."
    : sementara ? "Sedang menyusun. Turunkan tangan sebentar untuk mengakhiri kalimat, atau tekan Selesai."
      : "Tahan isyarat di depan kamera untuk mulai.";

  if (snap.mode === "kata" && snap.mode_utama !== "campuran") {
    $("#judulEjaan").textContent = "Kata & glosa";
    $("#nilaiEjaan").textContent = label(snap.prediksi || snap.glosa.at(-1) || "–");
  } else {
    $("#judulEjaan").textContent = "Ejaan & glosa";
    $("#nilaiEjaan").textContent = snap.buffer_huruf || "–";
  }
  $("#subEjaan").textContent = snap.glosa.length ? snap.glosa.join(" ") : "Glosa muncul di sini";

  $("#kandidat").innerHTML = snap.top3.length
    ? snap.top3.map(([l, pr]) => `<li><span>${esc(label(l))}</span><span>${persen(pr)}</span><span class="batang"><i style="width:${(pr * 100).toFixed(1)}%"></i></span></li>`).join("")
    : '<li class="kosong">Belum ada kandidat</li>';

  let pesan = "";
  const pr = snap.peringatan.at(-1);
  if (pr) pesan += `<div class="pesan bahaya" role="alert">${esc(pr)}</div>`;
  if (snap.saran) pesan += `<div class="pesan info"><span><b>Saran respon:</b> ${esc(snap.saran)}</span></div>`;
  if (snap.saran_koreksi) {
    const sk = snap.saran_koreksi;
    pesan += `<div class="pesan info"><span>Maksudnya <b>${esc(sk.saran)}</b>?</span><button class="btn kecil" data-aksi="koreksi">Ganti “${esc(sk.asli)}”</button></div>`;
  }
  const kp = $("#kotakPesan");
  if (kp.dataset.isi !== pesan) { kp.innerHTML = pesan; kp.dataset.isi = pesan; }

  $("#hitungRiwayat").textContent = snap.riwayat.length;
  $("#riwayat").innerHTML = [...snap.riwayat].reverse().map((k) => `<li>${esc(k)}</li>`).join("");
  renderJejak($("#jejak"), snap.log.slice(-10).reverse());

  // getar & suara
  const n = snap.glosa.length + snap.buffer_huruf.length;
  if (n > S.jumlahKonfirmasi && atur.getar) navigator.vibrate?.(25);
  S.jumlahKonfirmasi = n;
  if (atur.suara && snap.kalimat_final && snap.kalimat && snap.kalimat !== S.terucap) {
    S.terucap = snap.kalimat;
    bacakan(snap.kalimat);
  }
}

function renderJejak(tbody, log) {
  tbody.innerHTML = log.length
    ? log.map((j) => `<tr><td data-l="Aturan">${esc(j.aturan)}</td><td data-l="Nama">${esc(j.nama)}</td><td data-l="Hasil">${esc((j.detail || []).join("; "))}</td></tr>`).join("")
    : '<tr><td colspan="3" class="sub">Belum ada aturan yang menyala.</td></tr>';
}

function bacakan(teks) {
  if (!("speechSynthesis" in window) || !teks) { toast("Perangkat ini tidak mendukung suara."); return; }
  const synth = window.speechSynthesis;
  synth.cancel();
  const u = new SpeechSynthesisUtterance(teks);
  u.lang = "id-ID"; u.rate = 0.95;
  const suara = synth.getVoices().filter((v) => /^id[-_]ID$/i.test(v.lang));
  if (suara.length) u.voice = suara.find((v) => /google|damayanti|gadis|female/i.test(v.name)) || suara[0];
  synth.speak(u);
}

function perbaruiSampul() {
  const m = modelMode(atur.mode);
  if (S.kamera.aktif) return;
  if (!m && S.kb) $("#sampulTeks").textContent = `Model ${atur.mode} belum ada. Kamu tetap bisa menyalakan kamera untuk melihat pelacakan, lalu rekam & latih di tab Rekam data.`;
}

function setMode(mode) {
  atur.mode = mode; simpanAtur();
  $$('#panggung .segmen [data-mode]').forEach((b) => b.setAttribute("aria-checked", b.dataset.mode === mode));
  S.pen?.setMode(mode);
  if (S.pen) renderSnap(S.pen.snapshot());
  perbaruiSampul();
}

// ---------------- rekam data ----------------
function aturFormRekam() {
  const t = $("#rTipe").value;
  $("#rDurasiWrap").hidden = t === "huruf";
  $("#daftarLabel").innerHTML = S.kb.daftar(t === "kata" ? "kata" : "huruf").map((f) => `<option value="${esc(f.id)}">`).join("");
  $("#rJumlah").value = t === "huruf" ? 40 : 20;
  if (t === "huruf_gerak" && +$("#rDurasi").value > 2) $("#rDurasi").value = 1.5;
}

async function mulaiRekam() {
  if (!S.kamera.aktif) await mulaiKamera();
  if (!S.kamera.aktif) return;
  const lbl = $("#rLabel").value.trim().toUpperCase().replace(/[\s-]+/g, "_").replace(/[^A-Z0-9_]/g, "");
  if (!lbl) { toast("Isi label dulu."); $("#rLabel").focus(); return; }
  $("#rLabel").value = lbl;
  S.rekam = {
    tipe: $("#rTipe").value, label: lbl,
    nama: ($("#rNama").value.trim() || "anggota").replace(/[^\w-]/g, "_"),
    target: Math.max(1, +$("#rJumlah").value || 20), durasi: Math.max(1, +$("#rDurasi").value || 2),
    terekam: 0, f: 0, klip: null, tHitung: performance.now() / 1000 + 3,
  };
<<<<<<< HEAD
  if (S.rekam.tipe === "huruf_gerak" && S.kb?.frame(lbl)?.tipe !== "huruf") toast(`"${lbl}" bukan huruf/angka di basis pengetahuan. Untuk kata, pilih tipe Kata.`, 6000);
  else if (S.kb && !S.kb.frame(lbl) && !lbl.startsWith("_")) toast(`Catatan: "${lbl}" belum ada di kb/isyarat.json, tambahkan agar bisa dipakai di kalimat.`, 5000);
=======
  if (S.kb && !S.kb.frame(lbl) && !lbl.startsWith("_")) toast(`Catatan: "${lbl}" belum ada di kb/isyarat.json, tambahkan agar bisa dipakai di kalimat.`, 5000);
>>>>>>> 2883b48807ebc4f05d40ac546c78b6985b087713
  const b = $("#btnRekam");
  b.classList.add("merekam");
  b.querySelector("span").textContent = "Hentikan";
  statusRekam(S.rekam.tipe === "huruf" ? "Bersiap… tahan bentuk huruf di depan kamera." : "Bersiap… mulai dalam 3 detik.");
}

function hentikanRekam(pesan) {
  if (!S.rekam) return;
  const r = S.rekam;
  S.rekam = null;
  const b = $("#btnRekam");
  b.classList.remove("merekam");
  b.querySelector("span").textContent = "Mulai merekam";
  statusRekam(pesan || `Berhenti. ${r.terekam} sampel "${r.label}" tersimpan.`);
  renderDataset();
}

const statusRekam = (t) => { $("#statusRekam").textContent = t; };

function langkahRekam(raw, t) {
  const r = S.rekam;
  const besar = $("#prediksiBesar");
  if (!r) {
    besar.textContent = "●"; $("#statusLangsung").textContent = "Mode rekam data";
    $("#ejaanLangsung").textContent = adaTangan(raw) ? "Tangan terlihat" : "Tunjukkan tangan";
    $("#cincin").style.setProperty("--p", 0);
    return;
  }
  besar.textContent = label(r.label).slice(0, 6);
  besar.classList.toggle("panjang", r.label.length > 2);
  $("#meterRekam").style.width = `${(r.terekam / r.target) * 100}%`;
  $("#cincin").style.setProperty("--p", Math.round((r.terekam / r.target) * 100));
  if (t < r.tHitung) {
    const s = Math.ceil(r.tHitung - t);
    $("#statusLangsung").textContent = `Mulai dalam ${s}…`;
    $("#ejaanLangsung").textContent = `${r.terekam}/${r.target}`;
    return;
  }
  if (r.tipe === "huruf") {
    r.f++;
    if (adaTangan(raw) && r.f % 3 === 0) {
      Gudang.simpan({ tipe: "huruf", label: r.label, nama: r.nama, frames: [raw] });
      r.terekam++;
      statusRekam(`Merekam "${r.label}": ${r.terekam}/${r.target}. Variasikan sedikit posisi & jarak.`);
    }
    $("#statusLangsung").textContent = adaTangan(raw) ? "Merekam…" : "Tangan tidak terlihat";
  } else {
    if (!r.klip) { r.klip = []; r.tMulai = t; }
    r.klip.push(raw);
    const sisa = r.durasi - (t - r.tMulai);
    $("#statusLangsung").textContent = `Merekam klip… ${Math.max(0, sisa).toFixed(1)} dtk`;
    if (sisa <= 0) {
      const bertangan = r.klip.filter(adaTangan).length;
      if (bertangan >= 6) {
        Gudang.simpan({ tipe: r.tipe, label: r.label, nama: r.nama, frames: r.klip, durasi: t - r.tMulai });
        r.terekam++;
        statusRekam(`Klip ${r.terekam}/${r.target} tersimpan. Turunkan tangan, klip berikut mulai sebentar lagi.`);
      } else statusRekam("Klip dibuang: tangan terlalu jarang terlihat. Ulangi.");
      r.klip = null;
      r.tHitung = t + 1.5;
    }
  }
  $("#ejaanLangsung").textContent = `${r.terekam}/${r.target}`;
  if (r.terekam >= r.target) {
    navigator.vibrate?.([40, 60, 40]);
    hentikanRekam(`Selesai! ${r.terekam} sampel "${r.label}" tersimpan.${r.tipe === "huruf_gerak" ? " Tekan \"Latih model alfabet\" agar dipakai di mode Alfabet." : ""}`);
  }
}

async function renderDataset() {
  let items = [];
  try { items = await Gudang.semua(); } catch (e) { $("#tabelDataset").innerHTML = `<tr><td colspan="4">${esc(e.message)}</td></tr>`; return; }
  const folder = [...(S.rekamanFolder?.huruf || []), ...(S.rekamanFolder?.huruf_gerak || []), ...(S.rekamanFolder?.kata || [])];
  const grup = {};
  for (const it of [...items, ...folder]) {
    const k = `${it.tipe}|${it.label}`;
    grup[k] = grup[k] || { b: 0, f: 0, e: 0 };
    grup[k][it.ext ? "e" : it.folder ? "f" : "b"]++;
  }
  const baris = Object.entries(grup).sort();
  $("#totalSampel").textContent = `${items.length + folder.length} sampel`;
  const peringatan = ["huruf", "kata"].map((t) => [t, new Set(baris.filter(([k]) => k.startsWith(t + "|")).map(([k]) => k))])
    .filter(([, set]) => set.size === 1).map(([t]) => `<tr><td colspan="4"><div class="pesan info">Baru 1 label ${t}: model hanya mengecek "mirip atau tidak". Rekam label ${t} lain agar lebih akurat.</div></td></tr>`).join("");
  $("#tabelDataset").innerHTML = baris.length ? peringatan + baris.map(([k, n]) => {
    const [tipe, lbl] = k.split("|");
<<<<<<< HEAD
    const asal = [n.b ? `${n.b} browser` : "", n.f ? `${n.f} folder` : "", n.e ? `${n.e} publik` : ""].filter(Boolean).join(" + ");
    return `<tr><td>${tipe === "huruf_gerak" ? "huruf (gerak)" : tipe}</td><td>${esc(label(lbl))}</td><td class="angka">${asal}</td><td class="angka"><button class="btn sekunder" data-lihat="${esc(k)}" aria-label="Lihat bentuk tangan ${esc(lbl)}">Lihat</button> ${n.b ? `<button class="btn sekunder" data-hapus="${esc(k)}" aria-label="Hapus sampel browser ${esc(lbl)}">Hapus</button>` : ""}</td></tr>`;
=======
    const asal = [n.b ? `${n.b} browser` : "", n.f ? `${n.f} folder` : ""].filter(Boolean).join(" + ");
    return `<tr><td>${tipe}</td><td>${esc(label(lbl))}</td><td class="angka">${asal}</td><td class="angka"><button class="btn sekunder" data-lihat="${esc(k)}" aria-label="Lihat bentuk tangan ${esc(lbl)}">Lihat</button> ${n.b ? `<button class="btn sekunder" data-hapus="${esc(k)}" aria-label="Hapus sampel browser ${esc(lbl)}">Hapus</button>` : ""}</td></tr>`;
>>>>>>> 2883b48807ebc4f05d40ac546c78b6985b087713
  }).join("") : '<tr><td colspan="4" class="sub">Belum ada rekaman. Pilih label lalu tekan Mulai merekam.</td></tr>';
}

/** Tampilkan bentuk tangan yang tersimpan untuk satu label, agar rekaman yang keliru mudah terlihat. */
async function lihatLabel(k) {
  const [tipe, lbl] = k.split("|");
  const semua = [...(await Gudang.semua(tipe).catch(() => [])), ...(S.rekamanFolder?.[tipe] || [])].filter((x) => x.label === lbl);
  const pilih = [0, 0.33, 0.66, 0.99].map((f) => semua[Math.floor(f * (semua.length - 1))]).filter(Boolean);
  const kotak = $("#pratinjauLabel");
  kotak.hidden = false;
  kotak.innerHTML = `<div class="kepala-kartu"><h3>Bentuk tangan "${esc(label(lbl))}" (${semua.length} sampel)</h3><button class="btn sekunder kecil" type="button" data-tutup>Tutup</button></div>
    <p class="sub">Ditampilkan seperti di layar (dicerminkan). Pastikan bentuknya sama dengan cara kamu mengisyaratkan huruf ini. Kalau beda, hapus lalu rekam ulang.</p>
    <div class="grid-lihat">${pilih.map(() => "<canvas></canvas>").join("")}</div>`;
  kotak.querySelector("[data-tutup]").onclick = () => { kotak.hidden = true; };
  [...kotak.querySelectorAll("canvas")].forEach((cv, i) => {
    const smp = keSampel(pilih[i]);
    const raw = smp.raw || smp.seq[Math.floor(smp.seq.length / 2)];
    const ada = raw.filter(Boolean);
    if (!ada.length) return;
    let x0 = 1, x1 = 0, y0 = 1, y1 = 0;
    for (const t of ada) for (let j = 0; j < 21; j++) { x0 = Math.min(x0, t[j * 3]); x1 = Math.max(x1, t[j * 3]); y0 = Math.min(y0, t[j * 3 + 1]); y1 = Math.max(y1, t[j * 3 + 1]); }
    const sz = Math.max(x1 - x0, y1 - y0) * 1.25 || 1;
    const cx = (x0 + x1) / 2; const cy = (y0 + y1) / 2;
    const norm = raw.map((t) => {
      if (!t) return null;
      const r = new Float32Array(t);
      for (let j = 0; j < 21; j++) { r[j * 3] = 1 - ((t[j * 3] - cx) / sz + 0.5); r[j * 3 + 1] = (t[j * 3 + 1] - cy) / sz + 0.5; }
      return r;
    });
    requestAnimationFrame(() => gambarKerangka(cv, norm));
  });
  kotak.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ---------------- foto & video ----------------
async function prosesFoto(file) {
  const img = $("#imgFoto");
  const hasil = $("#hasilFoto");
  hasil.innerHTML = '<p class="sub">Memproses…</p>';
  $("#pratinjauFoto").hidden = false;
  img.src = URL.createObjectURL(file);
  await img.decode();
  try {
    await siapkanPelacak();
    const raw = await S.pelacak.deteksiGambar(img);
    gambarKerangka($("#kanvasFoto"), raw);
    if (!adaTangan(raw)) { hasil.innerHTML = '<div class="pesan info">Tangan tidak terdeteksi. Coba foto lebih terang atau tangan lebih dekat.</div>'; return; }
    const m = S.aktif.alfabet;
    if (!m) { hasil.innerHTML = `<div class="pesan info">${jumlahTangan(raw)} tangan terdeteksi, tetapi model alfabet belum ada.</div>`; return; }
    const [l, c, top3] = m.prediksi(m.fiturFrame(raw));
    const ragu = c < S.kb.parameter.ambang_huruf;
    hasil.innerHTML = `<div class="hasil-sim">${esc(label(l))} <span class="sub">${persen(c)} yakin</span></div>
      ${telapakTerbuka(raw) ? '<div class="pesan info">Telapak terbuka biasanya bukan huruf.</div>' : ""}
      ${ragu ? '<div class="pesan info">Keyakinan di bawah ambang (aturan R02): saat langsung, ini dianggap ragu-ragu.</div>' : ""}
      <ul class="kandidat">${top3.map(([a, p]) => `<li><span>${esc(label(a))}</span><span>${persen(p)}</span><span class="batang"><i style="width:${(p * 100).toFixed(1)}%"></i></span></li>`).join("")}</ul>`;
  } catch (e) {
    hasil.innerHTML = `<div class="pesan bahaya">${esc(e.message)}</div>`;
  }
}

let modeVideo = "alfabet";
async function prosesVideo(file) {
  const vid = $("#vidBerkas");
  const hasil = $("#hasilVideo");
  const mode = modeVideo;
  if (!modelMode(mode)) { hasil.innerHTML = `<div class="pesan info">Model ${mode} belum ada. Latih dulu di tab Rekam data atau letakkan file model di folder models/.</div>`; return; }
  hasil.innerHTML = '<p class="sub">Menyiapkan…</p>';
  $("#pratinjauVideo").hidden = false;
  vid.src = URL.createObjectURL(file);
  await new Promise((r) => { vid.onloadedmetadata = r; });
  await siapkanPelacak();
  S.pelacak.resetHalus();
  const pen = new Penerjemah(S.kb, S.aktif, mode);   // mode: alfabet | kata | campuran
  pen.setKepekaan(atur.kepekaanKata);
  pen.setKeseimbangan(atur.keseimbangan);
  let tAkhir = 0;
  const dasar = performance.now();
  const olah = (mediaTime) => {
    const raw = S.pelacak.deteksiVideo(vid, dasar + mediaTime * 1000, true);
    gambarKerangka($("#kanvasVideo"), raw);
    pen.proses(raw, mediaTime);
    tAkhir = mediaTime;
    $("#meterVideo").style.width = `${(mediaTime / (vid.duration || 1)) * 100}%`;
  };
  await new Promise((selesai) => {
    vid.onended = selesai;
    if (vid.requestVideoFrameCallback) {
      const cb = (_, meta) => { olah(meta.mediaTime); if (!vid.ended) vid.requestVideoFrameCallback(cb); };
      vid.requestVideoFrameCallback(cb);
    } else {
      const cb = () => { if (vid.ended) return; olah(vid.currentTime); requestAnimationFrame(cb); };
      requestAnimationFrame(cb);
    }
    hasil.innerHTML = '<p class="sub">Memutar & menerjemahkan…</p>';
    vid.play().catch(selesai);
  });
  const snap = pen.selesaikan(tAkhir + 10);
  $("#meterVideo").style.width = "100%";
  const semua = [...snap.riwayat, snap.kalimat].filter(Boolean);
  hasil.innerHTML = `<div class="label">Hasil</div><div class="hasil-sim">${esc(semua.join(" ") || "Tidak ada isyarat terkonfirmasi")}</div>
    <p class="sub">Glosa: ${esc(snap.glosa.join(" ") || "-")}</p>
    ${semua.length ? '<button class="btn sekunder" data-aksi="baca-video"><svg><use href="#i-suara"/></svg><span>Bacakan</span></button>' : ""}
    <details class="lipat"><summary>Jejak penalaran</summary><div class="gulir"><table class="tabel tumpuk"><tbody id="jejakVideo"></tbody></table></div></details>`;
  hasil.dataset.teks = semua.join(" ");
  renderJejak($("#jejakVideo"), snap.log.slice().reverse());
  if (atur.suara && semua.length) bacakan(semua.join(" "));
}

// ---------------- basis pengetahuan ----------------
const CONTOH = ["NAMA SAYA B U D I", "NAMA KAMU SIAPA", "SAYA MAKAN TIDAK", "TOLONG SAYA SAKIT", "KAMU MAU MINUM APA", "SELAMAT PAGI TEMAN", "H A L L O", "RUMAH KAMU DI_MANA"];

function jalankanSim() {
  const urutan = $("#inSim").value.trim().toUpperCase().split(/\s+/).filter(Boolean);
  const el = $("#hasilSim");
  try {
    const [snap, jejak] = simulasi(urutan, S.kb);
    el.innerHTML = `<div class="hasil-sim">${esc(snap.kalimat || "(kosong)")}</div>
      ${snap.peringatan.length ? `<div class="pesan bahaya">${esc(snap.peringatan.at(-1))}</div>` : ""}
      ${snap.saran ? `<div class="pesan info"><span><b>Saran respon:</b> ${esc(snap.saran)}</span></div>` : ""}
      ${snap.saran_koreksi ? `<div class="pesan info">Saran koreksi ejaan: ${esc(snap.saran_koreksi.asli)} → <b>${esc(snap.saran_koreksi.saran)}</b></div>` : ""}
      <div class="gulir tinggi"><table class="tabel tumpuk"><thead><tr><th>Aturan</th><th>Nama</th><th>Hasil</th></tr></thead><tbody id="jejakSim"></tbody></table></div>`;
    renderJejak($("#jejakSim"), jejak);
  } catch (e) {
    el.innerHTML = `<div class="pesan bahaya">${esc(e.message)}</div>`;
  }
}

function renderKB(tipe = "kata") {
  const kb = S.kb;
  $("#tabelFrame").innerHTML = kb.daftar(tipe).map((f) => `<tr><td data-l="ID">${esc(f.id)}</td><td data-l="Teks">${esc(f.teks)}</td><td data-l="Kelas kata">${esc(f.kelas_kata || "")}</td><td data-l="Kategori">${esc(f.kategori || "")}</td><td data-l="Saran">${esc(f.saran_respon || "")}</td></tr>`).join("");
  const kond = (k) => `${"slot" in k ? `${k.slot} dari ${k.dari}` : k.fakta} ${k.op} ${k.nilai_param ?? k.nilai_fakta ?? (k.nilai === undefined ? "" : JSON.stringify(k.nilai))}`;
  $("#tabelAturan").innerHTML = kb.aturan.map((r) => `<tr><td data-l="ID">${esc(r.id)}</td><td data-l="Nama">${esc(r.nama)}</td><td data-l="Prioritas" class="angka">${esc(r.prioritas)}</td><td data-l="JIKA">${esc(r.jika.map(kond).join(" DAN "))}</td><td data-l="MAKA">${esc(r.maka.map((a) => a.aksi).join(", "))}</td><td data-l="Penjelasan">${esc(r.penjelasan || "")}</td></tr>`).join("");
  $("#tabelKalimat").innerHTML = kb.aturanKalimat.map((r) => `<tr><td data-l="ID">${esc(r.id)}</td><td data-l="Jenis">${esc(r.jenis)}</td><td data-l="Nama">${esc(r.nama)}${r.asumsi ? " (asumsi)" : ""}</td><td data-l="Pola">${esc((r.pola || [r.syarat]).join(" "))}</td><td data-l="Hasil">${esc(r.kalimat ?? r.teks ?? r.tanda ?? JSON.stringify(r.urutan_baru))}</td></tr>`).join("");
}

// ---------------- tentang ----------------
async function renderTentang() {
  const baris = ["alfabet", "kata"].map((t) => {
    const m = S.aktif[t];
    return `<div class="pesan ${m ? "info" : "bahaya"}"><span><b>Model ${t}:</b> ${esc(namaModel(m))}${m?.json.akurasi ? ` · akurasi uji ${persen(m.json.akurasi)}` : ""}</span></div>`;
  });
  $("#infoModel").innerHTML = baris.join("");
  let ev = "";
  for (const t of ["alfabet", "kata"]) {
    try {
      const r = await fetch(`reports/perbandingan_${t}.json`, { cache: "no-cache" });
      if (!r.ok) continue;
      const d = await r.json();
      ev += `<h3>Perbandingan algoritma (${t})</h3><div class="gulir"><table class="tabel"><thead><tr><th>Algoritma</th><th class="angka">Akurasi</th><th class="angka">Tangan dibalik</th><th class="angka">ms/prediksi</th></tr></thead><tbody>${Object.entries(d).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="angka">${persen(v.akurasi)}</td><td class="angka">${persen(v.akurasi_cermin)}</td><td class="angka">${esc(v.ms_per_prediksi)}</td></tr>`).join("")}</tbody></table></div>`;
      const png = `reports/confusion_${t}.png`;
      if ((await fetch(png, { method: "HEAD" })).ok) ev += `<img src="${png}" alt="Confusion matrix ${t}" style="width:100%;border-radius:12px;margin-top:.6rem">`;
    } catch { /* tidak ada laporan */ }
  }
  $("#evaluasi").innerHTML = ev || '<p class="sub">Laporan evaluasi muncul di sini setelah menjalankan <code>scripts/latih_model.py</code> (folder <code>reports/</code>).</p>';
  const i = S.kamera.aktif ? S.kamera.info() : null;
  const data = [
    ["Versi aplikasi", VERSI_APP],
    ["Prosesor", `${navigator.hardwareConcurrency || "?"} inti`], ["Memori", navigator.deviceMemory ? `${navigator.deviceMemory} GB` : "tidak diketahui"],
    ["Akselerasi", S.pelacak ? `${S.pelacak.delegate} (${S.pelacak.asal})` : "belum dimuat"],
    ["Kamera", i ? `${i.lebar}×${i.tinggi}` : "mati"], ["Kualitas", atur.kualitas === "otomatis" ? `otomatis → ${KUALITAS[kualitasOtomatis()].label}` : KUALITAS[atur.kualitas].label],
    ["Mode aman", window.isSecureContext ? "ya (kamera boleh dipakai)" : "tidak (buka lewat https/localhost)"],
  ];
  $("#infoPerangkat").innerHTML = data.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join("");
}

// ---------------- pengaturan ----------------
const PARAM = [
  ["ambang_huruf", "Ambang keyakinan huruf", 0.2, 0.95, 0.05],
  ["stabil_huruf_detik", "Huruf ditahan (detik)", 0.1, 1.5, 0.05],
  ["ambang_kata", "Ambang keyakinan kata", 0.2, 0.95, 0.05],
  ["jeda_kata_detik", "Jeda antar-kata ejaan (detik)", 0.5, 3, 0.1],
  ["jeda_kalimat_detik", "Jeda akhir kalimat (detik)", 1, 6, 0.1],
  ["ambang_gerak", "Batas gerak huruf bergerak (makin kecil makin peka)", 1, 10, 0.5],
];
function renderParam() {
  const P = S.kb.parameter;
  $("#aParam").innerHTML = PARAM.map(([k, t, a, b, s]) => `<label class="param">${esc(t)}<output id="o-${k}">${P[k]}</output><input type="range" data-param="${k}" min="${a}" max="${b}" step="${s}" value="${P[k]}"></label>`).join("")
    + '<button type="button" class="btn sekunder kecil" id="btnParamBawaan">Kembalikan bawaan</button>';
}

function isiFormAtur() {
  $("#aKualitas").value = atur.kualitas; $("#aKerangka").checked = atur.kerangka; $("#aHalus").checked = atur.halus;
  $("#aHematDaya").checked = atur.hematDaya; $("#aTema").value = atur.tema; $("#aTeks").value = atur.teks;
  $("#aKepekaan").value = atur.kepekaanKata;
  $("#aKeseimbangan").value = atur.keseimbangan;
  $("#aKontras").checked = atur.kontras; $("#aSuara").checked = atur.suara; $("#aGetar").checked = atur.getar;
}

function ikatPengaturan() {
  const peta = { aKualitas: "kualitas", aKerangka: "kerangka", aHalus: "halus", aHematDaya: "hematDaya", aTema: "tema", aTeks: "teks", aKontras: "kontras", aSuara: "suara", aGetar: "getar", aModelAlfabet: "modelAlfabet", aModelKata: "modelKata", aKepekaan: "kepekaanKata", aKeseimbangan: "keseimbangan" };
  $("#dlgAtur").addEventListener("change", (e) => {
    const k = peta[e.target.id];
    if (!k) return;
    atur[k] = e.target.type === "checkbox" ? e.target.checked : e.target.value;
    simpanAtur(); terapkanTampilan();
    if (k === "kualitas" && S.kamera.aktif) mulaiKamera();
    if (k === "modelAlfabet" || k === "modelKata") aktifkanModel();
    if (k === "kepekaanKata") S.pen?.setKepekaan(atur.kepekaanKata);
    if (k === "keseimbangan") S.pen?.setKeseimbangan(atur.keseimbangan);
  });
  $("#dlgAtur").addEventListener("input", (e) => {
    const k = e.target.dataset.param;
    if (!k) return;
    S.kb.parameter[k] = +e.target.value;
    $(`#o-${k}`).textContent = e.target.value;
    atur.param[k] = +e.target.value; simpanAtur();
  });
  $("#dlgAtur").addEventListener("click", (e) => {
    if (e.target.id === "btnParamBawaan") {
      atur.param = {}; simpanAtur();
      Object.assign(S.kb.parameter, S.paramBawaan); renderParam();
    }
    if (e.target === $("#dlgAtur")) $("#dlgAtur").close();
  });
  $("#inModel").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      const m = new ModelIsyarat(JSON.parse(await f.text()), f.name);
      S.model.berkas[m.tipe] = m;
      aktifkanModel();
      toast(`Model ${m.tipe} dari ${f.name} dimuat (${m.kelas.length} kelas).`);
    } catch (err) { toast(`Gagal memuat model: ${err.message}`, 5000); }
    e.target.value = "";
  });
}

// ---------------- event ----------------
function ikatEvent() {
  $("#btnMulai").addEventListener("click", mulaiKamera);
  $("#btnKamera").addEventListener("click", () => (S.kamera.aktif ? hentikanKamera() : mulaiKamera()));
  $("#btnBalik").addEventListener("click", async () => {
    const hadap = S.kamera.hadap === "user" ? "environment" : "user";
    S.kamera.hadap = hadap;
    await mulaiKamera();
  });
  $("#btnLayar").addEventListener("click", () => {
    const p = $("#panggung");
    if (document.fullscreenElement) document.exitFullscreen();
    else (p.requestFullscreen || p.webkitRequestFullscreen)?.call(p)?.catch?.(() => toast("Layar penuh tidak didukung."));
  });
  $$("#panggung .segmen [data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("#btnSelesai").addEventListener("click", () => renderSnap(S.pen.selesaikan()));
  $("#btnHapus").addEventListener("click", () => { S.pen.hapusTerakhir(); renderSnap(S.pen.snapshot()); });
  $("#btnReset").addEventListener("click", () => { S.pen.reset(atur.mode); S.terucap = ""; S.jumlahKonfirmasi = 0; renderSnap(S.pen.snapshot()); });
  $("#btnBaca").addEventListener("click", () => {
    const s = S.pen.snapshot();
    const t = s.kalimat || [...s.daftar_kata, s.buffer_huruf.toLowerCase()].filter(Boolean).join(" ");
    if (t) bacakan(t); else toast("Belum ada teks untuk dibacakan.");
  });
  $("#kotakPesan").addEventListener("click", (e) => {
    if (e.target.closest("[data-aksi=koreksi]")) { S.pen.terapkanKoreksi(); renderSnap(S.pen.snapshot()); }
  });
  $("#btnAtur").addEventListener("click", () => { isiFormAtur(); $("#dlgAtur").showModal(); });

  // rekam
  $("#rTipe").addEventListener("change", aturFormRekam);
  $("#formRekam").addEventListener("submit", (e) => { e.preventDefault(); if (S.rekam) hentikanRekam(); else mulaiRekam(); });
  $("#tabelDataset").addEventListener("click", async (e) => {
    const lihat = e.target.closest("[data-lihat]")?.dataset.lihat;
    if (lihat) { lihatLabel(lihat); return; }
    const k = e.target.closest("[data-hapus]")?.dataset.hapus;
    if (!k) return;
    const [tipe, lbl] = k.split("|");
    const b = e.target.closest("button");
    if (b.dataset.yakin !== "1") { b.dataset.yakin = "1"; b.textContent = "Yakin?"; b.classList.add("bahaya"); setTimeout(() => { b.dataset.yakin = ""; b.textContent = "Hapus"; b.classList.remove("bahaya"); }, 3000); return; }
    await Gudang.hapusLabel(tipe, lbl);
    renderDataset();
    toast(`Sampel ${lbl} dihapus.`);
  });
  $("#btnLatihAlfabet").addEventListener("click", () => latihPribadi("alfabet"));
  $("#btnLatihKata").addEventListener("click", () => latihPribadi("kata"));
  $("#btnEksporData").addEventListener("click", async () => {
    const { blob, jumlah } = await eksporZip();
    if (!jumlah) { toast("Belum ada rekaman untuk diunduh."); return; }
    unduh(blob, `rekaman_isyarat_${new Date().toISOString().slice(0, 10)}.zip`);
    toast(`${jumlah} sampel diunduh. Ekstrak di folder proyek (isi sudah berstruktur data/rekaman/…).`, 5000);
  });
  $("#btnEksporModel").addEventListener("click", () => {
    const ada = ["alfabet", "kata"].filter((t) => S.model.pribadi[t]);
    if (!ada.length) { toast("Latih model dulu dari rekaman."); return; }
    for (const t of ada) unduh(new Blob([JSON.stringify(S.model.pribadi[t].json)], { type: "application/json" }), `model_${t}.web.json`);
    toast("Simpan file di folder models/ agar dimuat otomatis di perangkat lain.", 5000);
  });

  // berkas
  $("#inFoto").addEventListener("change", (e) => e.target.files[0] && prosesFoto(e.target.files[0]));
  $("#inVideo").addEventListener("change", (e) => e.target.files[0] && prosesVideo(e.target.files[0]));
  $$("#modeVideo [data-mode]").forEach((b) => b.addEventListener("click", () => {
    modeVideo = b.dataset.mode;
    $$("#modeVideo [data-mode]").forEach((x) => x.setAttribute("aria-checked", x === b));
  }));
  $("#hasilVideo").addEventListener("click", (e) => { if (e.target.closest("[data-aksi=baca-video]")) bacakan($("#hasilVideo").dataset.teks); });

  // pengetahuan
  $("#formSim").addEventListener("submit", (e) => { e.preventDefault(); jalankanSim(); });
  $("#contohSim").innerHTML = CONTOH.map((c) => `<button type="button">${esc(c)}</button>`).join("");
  $("#contohSim").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") { $("#inSim").value = e.target.textContent; jalankanSim(); } });
  $$("#filterFrame [data-tipe]").forEach((b) => b.addEventListener("click", () => {
    $$("#filterFrame [data-tipe]").forEach((x) => x.setAttribute("aria-checked", x === b));
    renderKB(b.dataset.tipe);
  }));

  // keyboard
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea, dialog") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (S.view !== "terjemah" && !["p", "P"].includes(e.key)) return;
    const aksi = {
      " ": () => $("#btnKamera").click(), Enter: () => $("#btnSelesai").click(), Backspace: () => $("#btnHapus").click(),
      r: () => $("#btnReset").click(), s: () => $("#btnBaca").click(), f: () => $("#btnLayar").click(),
      m: () => setMode({ alfabet: "kata", kata: "campuran", campuran: "alfabet" }[atur.mode] || "alfabet"), p: () => $("#btnAtur").click(),
    }[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (aksi) { e.preventDefault(); aksi(); }
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && S.pelacak) S.pelacak.resetHalus(); });
}

// ---------------- mulai ----------------
async function init() {
  if (location.protocol === "file:") {
    $("#sampul h1").textContent = "Buka lewat server lokal";
    $("#sampulTeks").innerHTML = "Browser memblokir kamera & modul jika dibuka langsung dari file. Jalankan <code>python jalankan_web.py</code> (atau klik <b>JALANKAN.bat</b> di Windows), lalu buka alamat yang muncul.";
    $("#btnMulai").hidden = true;
    $("#statusModel").textContent = "Perlu server";
    return;
  }
  ikatEvent();
  ikatPengaturan();
  try {
    S.kb = await BasisPengetahuan.muat("kb/");
  } catch (e) {
    $("#sampulTeks").textContent = `Basis pengetahuan gagal dimuat: ${e.message}`;
    return;
  }
  S.kb.parameter.ambang_gerak ??= 4;
  S.paramBawaan = { ...S.kb.parameter };
  Object.assign(S.kb.parameter, atur.param);
  const [a, k] = await Promise.all([muatModelDariURL("models/model_alfabet.web.json"), muatModelDariURL("models/model_kata.web.json")]);
  S.model.folder = { alfabet: a, kata: k };
  await muatRekamanFolder();
  await latihPribadi("kata", true).catch(() => {});
  await latihPribadi("alfabet", true).catch(() => {});
  S.pen = new Penerjemah(S.kb, S.aktif, atur.mode);
  S.pen.setKepekaan(atur.kepekaanKata);
  S.pen.setKeseimbangan(atur.keseimbangan);
  aktifkanModel();
  setMode(atur.mode);
  renderParam();
  renderKB("kata");
  aturFormRekam();
  tampilkanView();
  if ("serviceWorker" in navigator && window.isSecureContext) {
    // updateViaCache "none": sw.js selalu dicek ke server, jadi versi baru langsung terpasang.
    // Saat service worker baru mengambil alih, halaman dimuat ulang sekali agar kode baru yang tampil.
    const adaSebelumnya = !!navigator.serviceWorker.controller;
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (adaSebelumnya && !sessionStorage.getItem("isyarat.dimuatUlang")) { sessionStorage.setItem("isyarat.dimuatUlang", "1"); location.reload(); }
    });
    navigator.serviceWorker.register("sw.js", { updateViaCache: "none" }).then((r) => r.update()).catch((e) => console.warn("[sw]", e));
  }
}
init();
