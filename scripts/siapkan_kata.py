"""
LANGKAH 1b - Ekstraksi landmark dari dataset VIDEO isyarat kata.

Sumber yang didukung:
  * WL-BISINDO (Kaggle: glennleonali/wl-bisindo), nama file
    signer{S}_label{L}_sample{N}.mp4 -> label otomatis dari config.WL_BISINDO_LABEL
  * Folder video sendiri: <src>/<NAMA_KATA>/*.mp4   (mis. dataset_kata/HALO/01.mp4)
  * Rekaman dari scripts/rekam_data.py: data/rekaman/kata/<KATA>/*.npy

Contoh:
  python scripts/siapkan_kata.py --src dataset/wl-bisindo --proses 4
  python scripts/siapkan_kata.py --src dataset/wl-bisindo --uji-signer 5

Untuk aplikasi web (index.html), tambahkan --ke-rekaman: tiap video disimpan sebagai
data/rekaman/kata/<KATA>/ext_<sumber>_NNNN.npy sehingga langsung dipakai saat halaman dimuat:
  python scripts/siapkan_kata.py --src dataset/wl-bisindo --ke-rekaman --maks-per-kata 15
"""
from __future__ import annotations

import argparse
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

EKSTENSI = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
POLA_WL = re.compile(r"signer(\d+)_label(\d+)_sample(\d+)", re.I)


def label_dari_path(p: Path):
    m = POLA_WL.search(p.stem)
    if m:
        signer, label = int(m.group(1)), int(m.group(2))
        if label < len(config.WL_BISINDO_LABEL):
            return config.WL_BISINDO_LABEL[label], signer
    nama = p.parent.name.strip().upper().replace(" ", "_").replace("-", "_")
    if nama.isdigit() and int(nama) < len(config.WL_BISINDO_LABEL):
        nama = config.WL_BISINDO_LABEL[int(nama)]
    return nama, None


def ekstrak_video(args):
    path, lompat, lebar_maks = args
    from core.landmarks import DetektorTangan
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    with DetektorTangan(mode="video") as det:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % lompat == 0:
                h, w = frame.shape[:2]
                if w > lebar_maks:
                    frame = cv2.resize(frame, (lebar_maks, int(h * lebar_maks / w)))
                frames.append(det.deteksi(frame, int(i * 1000 / fps)))
            i += 1
    cap.release()
    if not frames:
        return None
    return np.stack(frames).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=[])
    ap.add_argument("--lompat", type=int, default=2,
                    help="ambil 1 dari tiap N frame (2 = 2x lebih cepat, akurasi hampir sama)")
    ap.add_argument("--lebar-maks", type=int, default=640)
    ap.add_argument("--proses", type=int, default=1, help="jumlah proses paralel (CPU)")
    ap.add_argument("--uji-signer", type=int, default=None,
                    help="signer WL-BISINDO yang dijadikan data uji (signer-independent)")
    ap.add_argument("--kata", nargs="*", default=None,
                    help="hanya ambil kata tertentu, mis. --kata SAYA MAKAN APA")
    ap.add_argument("--tanpa-rekaman", action="store_true")
    ap.add_argument("--out", default=str(config.FILE_KATA_NPZ))
    ap.add_argument("--ke-rekaman", action="store_true",
                    help="simpan tiap video ke data/rekaman/kata/<KATA>/ext_*.npy untuk aplikasi web")
    ap.add_argument("--maks-per-kata", type=int, default=15,
                    help="batas video per kata saat --ke-rekaman (aplikasi web memakai maks 15 sampel publik/kata)")
    ap.add_argument("--nama-sumber", default="wlbisindo", help="awalan nama file saat --ke-rekaman")
    args = ap.parse_args()
    filter_kata = {k.upper() for k in args.kata} if args.kata else None

    tugas, meta = [], []
    for src in args.src:
        for p in sorted(Path(src).rglob("*")):
            if p.suffix.lower() not in EKSTENSI:
                continue
            label, signer = label_dari_path(p)
            if filter_kata and label not in filter_kata:
                continue
            tugas.append((p, args.lompat, args.lebar_maks))
            split = "test" if (args.uji_signer and signer == args.uji_signer) else "train"
            meta.append((label, split, str(signer or Path(src).name)))
    print(f"[info] {len(tugas)} video ditemukan")

    X, y, split, sumber = [], [], [], []
    if tugas:
        if args.proses > 1:
            with Pool(args.proses) as pool:
                hasil = list(tqdm(pool.imap(ekstrak_video, tugas), total=len(tugas)))
        else:
            hasil = [ekstrak_video(t) for t in tqdm(tugas)]
        kosong = 0
        for seq, (label, sp, sb) in zip(hasil, meta):
            if seq is None or (~np.isnan(seq[:, :, 0, 0])).sum() < config.MIN_FRAME_BERTANGAN:
                kosong += 1
                continue
            X.append(seq)
            y.append(label)
            split.append(sp)
            sumber.append(sb)
        print(f"[info] video tanpa tangan / gagal dibaca: {kosong}")

    if args.ke_rekaman:
        hitung = {}
        for seq, label, sb in zip(X, y, sumber):
            n = hitung.get(label, 0) + 1
            if n > args.maks_per_kata:
                continue
            hitung[label] = n
            tujuan = config.REKAMAN_DIR / "kata" / label
            tujuan.mkdir(parents=True, exist_ok=True)
            np.save(tujuan / f"ext_{args.nama_sumber}_s{sb}_{n:04d}.npy", seq.astype(np.float32))
        print(f"[ok] {sum(hitung.values())} video disimpan ke {config.REKAMAN_DIR / 'kata'} "
              f"({len(hitung)} kata). Muat ulang halaman web untuk memakainya.")
        return

    if not args.tanpa_rekaman:
        folder = config.REKAMAN_DIR / "kata"
        for f in sorted(folder.glob("*/*.npy")) if folder.exists() else []:
            if filter_kata and f.parent.name.upper() not in filter_kata:
                continue
            X.append(np.load(f).astype(np.float32))
            y.append(f.parent.name.upper())
            split.append("train")
            sumber.append("rekaman")

    if not X:
        sys.exit("[error] Tidak ada data kata. Periksa --src atau rekam dulu dengan rekam_data.py")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(X), dtype=object)
    arr[:] = X
    np.savez_compressed(out, X=arr, y=np.array(y), split=np.array(split), sumber=np.array(sumber))
    u, c = np.unique(y, return_counts=True)
    print(f"[ok] {len(X)} sekuens disimpan ke {out}")
    print("     per kata:", dict(zip(u.tolist(), c.tolist())))


if __name__ == "__main__":
    main()
