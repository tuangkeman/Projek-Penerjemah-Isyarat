"""
Deteksi landmark tangan dengan MediaPipe Tasks API (HandLandmarker).

Catatan penting: MediaPipe versi baru (>= 0.10.30 / 1.x) sudah MENGHAPUS
`mp.solutions.hands`. Banyak tutorial lama memakai API itu dan akan error
"module 'mediapipe' has no attribute 'solutions'". Modul ini memakai
Tasks API yang didukung versi lama maupun baru.

Keluaran utama: array numpy berbentuk (2, 21, 3) berisi koordinat (x, y, z)
ternormalisasi [0..1] untuk maksimal 2 tangan. Slot tangan yang tidak
terdeteksi diisi NaN. Tangan diurutkan berdasarkan posisi pergelangan
(x paling kecil / paling kiri di gambar lebih dulu) supaya urutannya konsisten.
"""
from __future__ import annotations

import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config

SAMBUNGAN_TANGAN = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def pastikan_model_tangan() -> str:
    """Unduh model hand_landmarker.task bila belum ada. Mengembalikan path."""
    path = config.FILE_HAND_TASK
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[info] Mengunduh model MediaPipe ke {path} ...")
        urllib.request.urlretrieve(config.URL_HAND_TASK, path)
    return str(path)


def landmark_kosong() -> np.ndarray:
    return np.full((config.N_TANGAN, config.N_TITIK, 3), np.nan, dtype=np.float32)


def urutkan_tangan(raw: np.ndarray) -> np.ndarray:
    """Urutkan slot tangan berdasarkan x pergelangan; slot kosong di belakang."""
    ada = ~np.isnan(raw[:, 0, 0])
    idx = sorted(range(len(raw)), key=lambda i: (not ada[i], raw[i, 0, 0] if ada[i] else 0))
    return raw[idx]


def haluskan_landmark(raw: np.ndarray, sebelumnya: np.ndarray,
                      bobot_baru: float = 0.7,
                      ambang_lompatan: float = 0.25) -> np.ndarray:
    """Redam jitter titik sendi tanpa mencampur tangan yang berpindah mendadak."""
    hasil = landmark_kosong()
    bobot_baru = float(np.clip(bobot_baru, 0.0, 1.0))
    for i, tangan in enumerate(raw):
        ada_sekarang = not np.isnan(tangan[0, 0])
        if not ada_sekarang:
            continue
        lama = sebelumnya[i]
        ada_lama = not np.isnan(lama[0, 0])
        if ada_lama and np.linalg.norm(tangan[0, :2] - lama[0, :2]) <= ambang_lompatan:
            hasil[i] = bobot_baru * tangan + (1.0 - bobot_baru) * lama
        else:
            hasil[i] = tangan
    return hasil


def _tangan_duplikat(a: np.ndarray, b: np.ndarray) -> bool:
    """Deteksi dua hasil landmark yang sebenarnya berasal dari tangan sama."""
    jarak_pergelangan = float(np.linalg.norm(a[0, :2] - b[0, :2]))
    jarak_rata = float(np.linalg.norm(a[:, :2] - b[:, :2], axis=1).mean())
    return jarak_pergelangan < 0.08 and jarak_rata < 0.045


class DetektorTangan:
    """Pembungkus HandLandmarker.

    mode="image" -> tiap gambar diproses terpisah (foto, dataset).
    mode="video" -> memakai tracking antar-frame (lebih cepat & stabil untuk
                    kamera/video); wajib memberi timestamp_ms yang terus naik.
    """

    def __init__(self, mode: str = "image", jumlah_tangan: int = 2,
                 min_deteksi: float = 0.5, min_tracking: float = 0.5,
                 smoothing: bool | None = None):
        self.mode = mode
        self.smoothing = mode == "video" if smoothing is None else smoothing
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        opsi = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pastikan_model_tangan()),
            running_mode=running,
            num_hands=jumlah_tangan,
            min_hand_detection_confidence=min_deteksi,
            min_hand_presence_confidence=min_deteksi,
            min_tracking_confidence=min_tracking,
        )
        self._lm = vision.HandLandmarker.create_from_options(opsi)
        self._ts_terakhir = -1
        self._raw_sebelumnya = landmark_kosong()

    def deteksi(self, bgr: np.ndarray, timestamp_ms: int | None = None) -> np.ndarray:
        """Deteksi tangan pada gambar BGR (format OpenCV). Return (2, 21, 3)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gambar = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.mode == "video":
            ts = int(timestamp_ms or 0)
            if ts <= self._ts_terakhir:
                ts = self._ts_terakhir + 1
            self._ts_terakhir = ts
            hasil = self._lm.detect_for_video(gambar, ts)
        else:
            hasil = self._lm.detect(gambar)

        raw = landmark_kosong()
        terpilih = []
        for tangan in hasil.hand_landmarks:
            kandidat = np.array([[p.x, p.y, p.z] for p in tangan], dtype=np.float32)
            if any(_tangan_duplikat(kandidat, sebelumnya) for sebelumnya in terpilih):
                continue
            terpilih.append(kandidat)
            if len(terpilih) == config.N_TANGAN:
                break
        for i, tangan in enumerate(terpilih):
            raw[i] = tangan
        raw = urutkan_tangan(raw)
        if self.smoothing:
            raw = haluskan_landmark(raw, self._raw_sebelumnya)
            self._raw_sebelumnya = raw.copy()
        return raw

    def tutup(self):
        self._lm.close()
        self._raw_sebelumnya = landmark_kosong()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.tutup()


def gambar_kerangka(bgr: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Gambar titik & garis tangan di atas frame (in-place, juga dikembalikan)."""
    h, w = bgr.shape[:2]
    warna = [(0, 200, 255), (255, 120, 0)]
    for s, tangan in enumerate(raw):
        if np.isnan(tangan[0, 0]):
            continue
        pts = [(int(x * w), int(y * h)) for x, y, _ in tangan]
        for a, b in SAMBUNGAN_TANGAN:
            cv2.line(bgr, pts[a], pts[b], warna[s % 2], 2)
        for p in pts:
            cv2.circle(bgr, p, 3, (255, 255, 255), -1)
    return bgr


def ada_tangan(raw: np.ndarray) -> bool:
    return bool((~np.isnan(raw[:, 0, 0])).any())
