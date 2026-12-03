"""
Ekstraksi fitur dari landmark tangan.

Ide utama: model TIDAK melihat piksel, tetapi "bentuk" tangan.
Setiap tangan dinormalisasi:
  1. digeser sehingga pergelangan (titik 0) menjadi titik asal (0,0,0)
  2. diskalakan dengan jarak pergelangan -> pangkal jari tengah (titik 9)
Hasilnya tidak terpengaruh posisi tangan di layar, jarak ke kamera, atau
resolusi kamera, sehingga model lebih tahan terhadap latar/orang berbeda.

Fitur 1 frame (statis, alfabet)  = 2 x 63 (bentuk tangan) + 2 (flag ada tangan)
                                   + 2 (posisi relatif tangan 2 terhadap tangan 1)
                                 = 130 angka
Fitur 1 frame (dinamis, kata)    = 130 + 4 (posisi pergelangan absolut 2 tangan)
                                 = 134 angka
Fitur sekuens kata               = PANJANG_SEKUENS x 134 + 134 (rata-rata gerak)
"""
from __future__ import annotations

import numpy as np

import config
from core.landmarks import urutkan_tangan

DIM_STATIS = 130
DIM_DINAMIS = 134


def telapak_terbuka(raw: np.ndarray) -> bool:
    """True bila satu tangan menunjukkan lima jari yang memanjang."""
    for tangan in raw:
        if np.isnan(tangan[0, 0]):
            continue
        pergelangan = tangan[0, :2]
        pasangan = ((4, 3), (8, 6), (12, 10), (16, 14), (20, 18))
        memanjang = 0
        for ujung, ruas in pasangan:
            jarak_ujung = np.linalg.norm(tangan[ujung, :2] - pergelangan)
            jarak_ruas = np.linalg.norm(tangan[ruas, :2] - pergelangan)
            if jarak_ujung > jarak_ruas * 1.12:
                memanjang += 1
        return memanjang == 5
    return False


def _skala(tangan: np.ndarray) -> float:
    s = float(np.linalg.norm(tangan[9, :2] - tangan[0, :2]))
    return s if s > 1e-6 else 1.0


def fitur_frame(raw: np.ndarray, dengan_posisi: bool = False) -> np.ndarray:
    """raw (2,21,3) -> vektor fitur 1 frame."""
    bentuk = np.zeros((2, 63), dtype=np.float32)
    flag = np.zeros(2, dtype=np.float32)
    skala = []
    for i in range(2):
        t = raw[i]
        if np.isnan(t[0, 0]):
            continue
        s = _skala(t)
        skala.append(s)
        bentuk[i] = ((t - t[0]) / s).reshape(-1)
        flag[i] = 1.0

    relatif = np.zeros(2, dtype=np.float32)
    if flag.all():
        s = float(np.mean(skala))
        relatif = ((raw[1, 0, :2] - raw[0, 0, :2]) / s).astype(np.float32)

    bagian = [bentuk.reshape(-1), flag, relatif]
    if dengan_posisi:
        pos = np.nan_to_num(raw[:, 0, :2], nan=0.0).reshape(-1).astype(np.float32)
        bagian.append(pos)
    return np.concatenate(bagian)


def cermin(raw: np.ndarray) -> np.ndarray:
    """Balik horizontal (tangan kanan <-> kiri). Penting karena webcam
    sering ter-mirror dan pengguna bisa kidal."""
    r = raw.copy()
    r[..., 0] = 1.0 - r[..., 0]
    if r.ndim == 3:
        return urutkan_tangan(r)
    return np.stack([urutkan_tangan(f) for f in r])


def augmentasi(raw: np.ndarray, rng: np.random.Generator,
               sudut_maks: float = 15.0, skala_maks: float = 0.10,
               derau: float = 0.004) -> np.ndarray:
    """Rotasi kecil, skala, dan derau acak pada landmark (frame atau sekuens)."""
    r = raw.copy()
    tetap = ~np.isnan(r)
    pusat = np.nanmean(r[..., :2].reshape(-1, 2), axis=0)
    if np.isnan(pusat).any():
        return r
    a = np.deg2rad(rng.uniform(-sudut_maks, sudut_maks))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    sk = 1.0 + rng.uniform(-skala_maks, skala_maks)
    xy = (r[..., :2] - pusat) @ rot.T * sk + pusat
    r[..., :2] = xy
    r = r + rng.normal(0, derau, r.shape).astype(np.float32)
    r[~tetap] = np.nan
    return r


def rapikan_sekuens(seq: np.ndarray) -> np.ndarray:
    """Buang frame tanpa tangan di awal & akhir sekuens (T,2,21,3)."""
    ada = ~np.isnan(seq[:, :, 0, 0]).all(axis=1)
    if not ada.any():
        return seq[:0]
    idx = np.where(ada)[0]
    return seq[idx[0]: idx[-1] + 1]


def resample_sekuens(seq: np.ndarray, panjang: int = config.PANJANG_SEKUENS) -> np.ndarray:
    idx = np.linspace(0, len(seq) - 1, panjang).round().astype(int)
    return seq[idx]


def fitur_sekuens(seq: np.ndarray, panjang: int = config.PANJANG_SEKUENS) -> np.ndarray | None:
    """seq (T,2,21,3) -> vektor fitur tetap. None jika tangan terlalu sedikit."""
    seq = rapikan_sekuens(seq)
    if len(seq) < 2:
        return None
    n_bertangan = int((~np.isnan(seq[:, :, 0, 0]).all(axis=1)).sum())
    if n_bertangan < config.MIN_FRAME_BERTANGAN:
        return None
    seq = resample_sekuens(seq, panjang)
    per_frame = np.stack([fitur_frame(f, dengan_posisi=True) for f in seq])
    posisi = per_frame[:, DIM_STATIS:DIM_DINAMIS].reshape(panjang, 2, 2)
    for tangan in range(2):
        terlihat = ~np.isnan(seq[:, tangan, 0, 0])
        if terlihat.any():
            awal = posisi[np.flatnonzero(terlihat)[0], tangan].copy()
            posisi[terlihat, tangan] -= awal
    per_frame[:, DIM_STATIS:DIM_DINAMIS] = posisi.reshape(panjang, -1)
    gerak = np.abs(np.diff(per_frame, axis=0)).mean(axis=0)
    return np.concatenate([per_frame.reshape(-1), gerak]).astype(np.float32)


def dim_sekuens(panjang: int = config.PANJANG_SEKUENS) -> int:
    return panjang * DIM_DINAMIS + DIM_DINAMIS


# ---------------------------------------------------------------------------
# FITUR VERSI 2 (alfabet) - lebih tahan terhadap kondisi kamera langsung.
# Versi 1 memakai koordinat mentah relatif pergelangan, sehingga tangan yang
# sedikit miring/berputar atau berubah kedalaman (z) mudah tertukar huruf lain
# (mis. C terbaca R). Versi 2 menambahkan:
#   * tangan diputar ke orientasi baku (pergelangan -> pangkal jari tengah tegak)
#   * sudut tekuk tiap ruas jari dan jarak antar-ujung jari (tidak terpengaruh rotasi)
#   * bobot z diperkecil (z dari MediaPipe paling berisik)
#   * arah tangan tetap disimpan sebagai cos/sin sudut
# Dipakai tanpa StandardScaler (bobot sudah diatur di sini).
# Versi JS identik ada di web/js/fitur.js (fiturFrameV2).
# ---------------------------------------------------------------------------
_JARI = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
_UJUNG = [4, 8, 12, 16, 20]
DIM_TANGAN_V2 = 42 + 21 + 15 + 15 + 2
DIM_STATIS_V2 = DIM_TANGAN_V2 * 2 + 4


def _kos_sudut(a, b, c) -> float:
    u, v = a - b, c - b
    n = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.dot(u, v) / n) if n > 1e-9 else 1.0


def fitur_tangan_v2(t: np.ndarray) -> np.ndarray:
    p = t.astype(np.float64) - t[0].astype(np.float64)
    s = float(np.linalg.norm(p[9, :2]))
    p = p / (s if s > 1e-6 else 1.0)
    ang = float(np.arctan2(p[9, 0], -p[9, 1]))
    c, si = np.cos(-ang), np.sin(-ang)
    xy = p[:, :2] @ np.array([[c, si], [-si, c]])
    z = p[:, 2]
    lekuk = []
    for f in _JARI:
        q = [0] + f
        for i in range(1, 4):
            lekuk.append(_kos_sudut(p[q[i - 1]], p[q[i]], p[q[i + 1]]))
    p3 = np.c_[xy, z * 0.5]
    jarak = [float(np.linalg.norm(p3[a] - p3[b])) for i, a in enumerate(_UJUNG) for b in _UJUNG[i + 1:]]
    jarak += [float(np.linalg.norm(p3[a])) for a in _UJUNG]
    return np.concatenate([xy.ravel(), z * 0.5, np.array(lekuk) * 1.5, np.array(jarak) * 1.5,
                           [np.cos(ang) * 2, np.sin(ang) * 2]])


def fitur_frame_v2(raw: np.ndarray) -> np.ndarray:
    """raw (2,21,3) -> vektor fitur versi 2 (194 angka)."""
    bagian, flag, skala = [], np.zeros(2), []
    for i in range(2):
        t = raw[i]
        if np.isnan(t[0, 0]):
            bagian.append(np.zeros(DIM_TANGAN_V2))
            continue
        bagian.append(fitur_tangan_v2(t))
        flag[i] = 1
        skala.append(_skala(t))
    rel = np.zeros(2)
    if flag.all():
        rel = (raw[1, 0, :2] - raw[0, 0, :2]) / float(np.mean(skala))
    return np.concatenate(bagian + [flag * 3, rel]).astype(np.float32)


# ---------------------------------------------------------------------------
# KLIP HURUF (data/rekaman/huruf_gerak): huruf yang direkam sebagai klip pendek.
# Sama dengan energiGerak / klipBergerak di web/js (penerjemah.js, app.js).
# ---------------------------------------------------------------------------
_UJUNG = (4, 8, 12, 16, 20)


def energi_gerak(buf: list[tuple[float, np.ndarray]]) -> float:
    """Energi gerak per detik (persentil 75) dari [(t, raw)], dinormalisasi ukuran tangan."""
    nilai = []
    for (ta, a), (tb, b) in zip(buf, buf[1:]):
        dt = max(tb - ta, 1e-3)
        for h in range(2):
            p, q = a[h], b[h]
            if np.isnan(p[0, 0]) or np.isnan(q[0, 0]):
                continue
            s = float(np.hypot(*(p[9, :2] - p[0, :2]))) or 1.0
            jari = sum(float(np.hypot(*((q[u, :2] - q[0, :2]) - (p[u, :2] - p[0, :2])))) for u in _UJUNG)
            nilai.append((jari / 5 + float(np.hypot(*(q[0, :2] - p[0, :2])))) / s / dt)
    if len(nilai) < 3:
        return 0.0
    nilai.sort()
    return nilai[int(len(nilai) * 0.75)]


def klip_bergerak(seq: np.ndarray, durasi: float = 2.0) -> float:
    """Energi gerak terbesar dalam jendela 8 frame di sepanjang klip."""
    dt = durasi / max(len(seq), 1)
    buf = [(i * dt, r) for i, r in enumerate(seq)]
    return max((energi_gerak(buf[i:i + 8]) for i in range(0, max(len(buf) - 3, 1), 2)), default=0.0)


def pose_dari_klip(seq: np.ndarray, n: int = 6) -> list[np.ndarray]:
    """Ambil maks n frame bertangan yang tersebar rata dari satu klip."""
    ada = [r for r in seq if not np.isnan(r[:, 0, 0]).all()]
    n = min(n, len(ada))
    return [ada[int((i + 0.5) * len(ada) / n)] for i in range(n)]


def muat_klip_huruf(folder, ambang: float = 5.0):
    """data/rekaman/huruf_gerak/<HURUF>/*.npy -> (klip_bergerak[(label, seq)], pose_diam[(label, raw)]).
    Klip yang tangannya diam dipakai sebagai contoh pose biasa; klip yang bergerak (R jentik, J, Z)
    hanya dipakai aplikasi web (mode Alfabet mengenalinya dari gerakan)."""
    from pathlib import Path
    gerak, pose = [], []
    folder = Path(folder)
    for f in sorted(folder.glob("*/*.npy")) if folder.exists() else []:
        seq = np.load(f).astype(np.float32)
        if seq.ndim != 4 or seq.shape[1:] != (2, 21, 3):
            continue
        label = f.parent.name.upper()
        if klip_bergerak(seq) >= ambang:
            gerak.append((label, seq))
        else:
            pose += [(label, r) for r in pose_dari_klip(seq)]
    return gerak, pose
