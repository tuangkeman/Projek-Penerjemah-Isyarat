// Kamera + pelacakan tangan MediaPipe HandLandmarker di browser (WASM, GPU bila ada).
// Aset dimuat lokal dulu (web/vendor, models/hand_landmarker.task) lalu CDN sebagai cadangan.

import { dariMediaPipe, haluskanLandmark, landmarkKosong, SAMBUNGAN_TANGAN } from "./fitur.js";

const VERSI_MP = "0.10.35";
const lokal = (rel) => new URL(rel, import.meta.url).href;
const SUMBER = {
  bundle: [lokal("../vendor/mediapipe/vision_bundle.mjs"), `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSI_MP}/vision_bundle.mjs`],
  wasm: [lokal("../vendor/mediapipe/wasm"), `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSI_MP}/wasm`],
  model: [lokal("../../models/hand_landmarker.task"),
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"],
};

export const KUALITAS = {
  hemat: { w: 640, h: 480, label: "Hemat (480p)" },
  seimbang: { w: 1280, h: 720, label: "Seimbang (720p)" },
  tajam: { w: 1920, h: 1080, label: "Tajam (1080p)" },
};

/** Pilih kualitas awal sesuai kemampuan perangkat. */
export function kualitasOtomatis() {
  const inti = navigator.hardwareConcurrency || 4;
  const mem = navigator.deviceMemory || 4;
  const ponsel = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  if (inti <= 4 || mem <= 2) return "hemat";
  if (ponsel) return "seimbang";
  return inti >= 8 && mem >= 8 ? "tajam" : "seimbang";
}

async function adaURL(url) {
  try {
    const r = await fetch(url, { method: "HEAD", cache: "no-cache" });
    return r.ok;
  } catch { return false; }
}

export class Pelacak {
  constructor() {
    this.video = null; this.gambar = null; this.delegate = "?";
    this.sebelum = landmarkKosong(); this.tsTerakhir = -1;
  }

  async siapkan(progres = () => {}) {
    progres("Memuat mesin MediaPipe…");
    let lib = null;
    for (const [i, u] of SUMBER.bundle.entries()) {
      try { lib = await import(u); this.asal = i ? "CDN" : "lokal"; break; } catch (e) { console.warn("[mp]", u, e); }
    }
    if (!lib) throw new Error("Pustaka MediaPipe tidak bisa dimuat. Periksa koneksi internet atau folder web/vendor.");
    this.lib = lib;
    const wasm = (await adaURL(`${SUMBER.wasm[0]}/vision_wasm_internal.js`)) ? SUMBER.wasm[0] : SUMBER.wasm[1];
    this.fileset = await lib.FilesetResolver.forVisionTasks(wasm);
    progres("Memuat model tangan…");
    this.modelPath = (await adaURL(SUMBER.model[0])) ? SUMBER.model[0] : SUMBER.model[1];
    this.video = await this.buat("VIDEO", progres);
  }

  /** Bangun ulang pelacak video dengan delegate tertentu ("GPU"/"CPU"). */
  async gantiDelegate(delegate) {
    const lama = this.video;
    this.video = await this.lib.HandLandmarker.createFromOptions(this.fileset, {
      baseOptions: { modelAssetPath: this.modelPath, delegate }, runningMode: "VIDEO", numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    this.delegate = delegate;
    this.tsTerakhir = -1;
    lama?.close();
  }

  async buat(runningMode, progres = () => {}) {
    const opsi = (delegate) => ({
      baseOptions: { modelAssetPath: this.modelPath, delegate },
      runningMode, numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try {
      const lm = await this.lib.HandLandmarker.createFromOptions(this.fileset, opsi("GPU"));
      this.delegate = "GPU";
      return lm;
    } catch (e) {
      console.warn("[mp] GPU tidak tersedia, pakai CPU", e);
      progres("GPU tidak tersedia, memakai CPU…");
      this.delegate = "CPU";
      return this.lib.HandLandmarker.createFromOptions(this.fileset, opsi("CPU"));
    }
  }

  /** Deteksi 1 frame video. smoothing = peredam jitter seperti core/landmarks.py */
  deteksiVideo(sumber, tsMs, smoothing = true) {
    let ts = Math.round(tsMs);
    if (ts <= this.tsTerakhir) ts = this.tsTerakhir + 1;
    this.tsTerakhir = ts;
    let raw = dariMediaPipe(this.video.detectForVideo(sumber, ts));
    if (smoothing) { raw = haluskanLandmark(raw, this.sebelum); this.sebelum = raw; }
    return raw;
  }

  resetHalus() { this.sebelum = landmarkKosong(); }

  async deteksiGambar(img) {
    if (!this.gambar) this.gambar = await this.buat("IMAGE");
    return dariMediaPipe(this.gambar.detect(img));
  }
}

export class Kamera {
  constructor(video) { this.video = video; this.stream = null; this.hadap = "user"; }

  get aktif() { return !!this.stream; }

  async mulai(kualitas = "seimbang", hadap = this.hadap) {
    this.berhenti();
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(window.isSecureContext ? "Browser ini tidak mendukung akses kamera."
        : "Kamera hanya bisa dibuka lewat https:// atau http://localhost. Lihat panduan di README.");
    }
    const k = KUALITAS[kualitas] || KUALITAS.seimbang;
    const minta = (video) => navigator.mediaDevices.getUserMedia({ audio: false, video });
    try {
      this.stream = await minta({ facingMode: hadap, width: { ideal: k.w }, height: { ideal: k.h }, frameRate: { ideal: 30, max: 30 } });
    } catch (e) {
      if (e.name === "NotAllowedError") throw new Error("Izin kamera ditolak. Izinkan kamera di pengaturan browser lalu coba lagi.");
      this.stream = await minta(true);
    }
    this.hadap = hadap;
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.playsInline = true;
    await this.video.play();
    if (!this.video.videoWidth) await new Promise((r) => this.video.addEventListener("loadedmetadata", r, { once: true }));
    return this.info();
  }

  info() {
    const t = this.stream?.getVideoTracks()[0];
    const s = t?.getSettings?.() || {};
    return { lebar: this.video.videoWidth, tinggi: this.video.videoHeight, fps: s.frameRate ? Math.round(s.frameRate) : null, hadap: this.hadap };
  }

  berhenti() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  static async jumlahKamera() {
    try { return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput").length; }
    catch { return 1; }
  }
}

/** Gambar kerangka tangan di kanvas overlay (ukuran mengikuti tampilan x devicePixelRatio). */
export function gambarKerangka(cv, raw, opsi = {}) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(cv.clientWidth * dpr);
  const H = Math.round(cv.clientHeight * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const g = cv.getContext("2d");
  g.clearRect(0, 0, W, H);
  if (!raw) return;
  const warna = opsi.warna || ["#ff7a59", "#ffd166"];
  const tebal = Math.max(2, Math.min(W, H) / 220);
  raw.forEach((t, s) => {
    if (!t) return;
    const P = (i) => [t[i * 3] * W, t[i * 3 + 1] * H];
    g.lineCap = "round";
    g.strokeStyle = warna[s % 2];
    g.lineWidth = tebal * 1.6;
    g.shadowColor = "rgba(0,0,0,.45)";
    g.shadowBlur = tebal * 2;
    g.beginPath();
    for (const [a, b] of SAMBUNGAN_TANGAN) {
      const [x1, y1] = P(a); const [x2, y2] = P(b);
      g.moveTo(x1, y1); g.lineTo(x2, y2);
    }
    g.stroke();
    g.shadowBlur = 0;
    for (let i = 0; i < 21; i++) {
      const [x, y] = P(i);
      const ujung = i % 4 === 0 && i > 0;
      g.beginPath();
      g.arc(x, y, tebal * (ujung ? 2.2 : 1.4), 0, Math.PI * 2);
      g.fillStyle = ujung ? warna[s % 2] : "#fff";
      g.fill();
      if (ujung) { g.lineWidth = tebal * 0.8; g.strokeStyle = "#fff"; g.stroke(); }
    }
  });
}
