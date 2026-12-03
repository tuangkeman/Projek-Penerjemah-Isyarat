"""
LANGKAH 1a - Ekstraksi landmark dari dataset FOTO alfabet BISINDO (A-Z).

Dataset yang didukung (boleh lebih dari satu sekaligus):
  * rhiosutoyo/Indonesian-Sign-Language-BISINDO-Hand-Sign-Detection-Dataset
    (folder train/ & test/ berisi .jpg + .xml)
  * Kaggle achmadnoer/alfabet-bisindo  (folder per huruf: A/, B/, ...)
  * Dataset Roboflow format "Folder" atau "Pascal VOC"
  * Rekaman sendiri dari scripts/rekam_data.py (data/rekaman/huruf/<H>/*.npy)

Contoh:
  python scripts/siapkan_alfabet.py --src dataset/bisindo_rhio dataset/alfabet_kaggle
"""
from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from core.landmarks import DetektorTangan, ada_tangan

EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HURUF = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def baca_xml(path_gambar: Path):
    """Kembalikan (label, bbox) dari file Pascal VOC .xml bila ada."""
    xml = path_gambar.with_suffix(".xml")
    if not xml.exists():
        return None, None
    root = ET.parse(xml).getroot()
    obj = root.find("object")
    if obj is None:
        return None, None
    nama = obj.findtext("name", "").strip().upper()
    bb = obj.find("bndbox")
    box = None
    if bb is not None:
        box = [int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]
    return nama, box


def tebak_label(path: Path) -> str | None:
    nama, _ = baca_xml(path)
    if nama in HURUF:
        return nama
    if path.parent.name.upper() in HURUF:
        return path.parent.name.upper()
    m = re.match(r"^([A-Za-z])[._\- ]", path.name)
    if m:
        return m.group(1).upper()
    return None


def tebak_split(path: Path) -> str:
    bagian = {p.lower() for p in path.parts}
    if "test" in bagian or "valid" in bagian or "val" in bagian:
        return "test"
    return "train"


def kumpulkan_gambar(sumber: Path) -> list[Path]:
    if (sumber / "train").is_dir() and (sumber / "test").is_dir():
        folder = [sumber / "train", sumber / "test"]
        if (sumber / "valid").is_dir():
            folder.append(sumber / "valid")
    else:
        folder = [sumber]
    hasil = []
    for f in folder:
        hasil += [p for p in f.rglob("*") if p.suffix.lower() in EKSTENSI]
    unik = {}
    for p in sorted(hasil):
        unik.setdefault(p.name, p)
    return list(unik.values())


def deteksi_dengan_cadangan(det: DetektorTangan, img: np.ndarray, box):
    raw = det.deteksi(img)
    if ada_tangan(raw) or box is None:
        return raw
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * 0.4), int((y2 - y1) * 0.4)
    x1, y1, x2, y2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
    potong = img[y1:y2, x1:x2]
    if potong.size == 0:
        return raw
    r = det.deteksi(potong)
    if not ada_tangan(r):
        return raw
    r[..., 0] = (r[..., 0] * (x2 - x1) + x1) / w
    r[..., 1] = (r[..., 1] * (y2 - y1) + y1) / h
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=[], help="folder dataset gambar")
    ap.add_argument("--tanpa-rekaman", action="store_true",
                    help="jangan ikutkan data/rekaman/huruf")
    ap.add_argument("--out", default=str(config.FILE_ALFABET_NPZ))
    args = ap.parse_args()

    X, y, split, sumber = [], [], [], []
    gagal = 0
    with DetektorTangan(mode="image", min_deteksi=0.3) as det:
        for src in args.src:
            src = Path(src)
            files = kumpulkan_gambar(src)
            print(f"[info] {src}: {len(files)} gambar")
            for p in tqdm(files, desc=src.name):
                label = tebak_label(p)
                if label is None:
                    continue
                img = cv2.imread(str(p))
                if img is None:
                    continue
                _, box = baca_xml(p)
                raw = deteksi_dengan_cadangan(det, img, box)
                if not ada_tangan(raw):
                    gagal += 1
                    continue
                X.append(raw)
                y.append(label)
                split.append(tebak_split(p))
                sumber.append(src.name)

    if not args.tanpa_rekaman:
        folder = config.REKAMAN_DIR / "huruf"
        for f in sorted(folder.glob("*/*.npy")) if folder.exists() else []:
            X.append(np.load(f).astype(np.float32))
            y.append(f.parent.name.upper())
            split.append("train")
            sumber.append("rekaman")
        # klip huruf (data/rekaman/huruf_gerak): klip yang diam ikut sebagai pose
        from core.features import muat_klip_huruf
        gerak, pose = muat_klip_huruf(config.REKAMAN_DIR / "huruf_gerak")
        for label, raw in pose:
            X.append(raw); y.append(label); split.append("train"); sumber.append("rekaman_klip")
        if gerak:
            print(f"[info] {len(gerak)} klip huruf bergerak ({', '.join(sorted({l for l, _ in gerak}))}) "
                  "hanya dipakai di aplikasi web (mode Alfabet mengenalinya dari gerakan).")

    if not X:
        sys.exit("[error] Tidak ada data. Periksa argumen --src.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.stack(X), y=np.array(y), split=np.array(split),
                        sumber=np.array(sumber))
    label_unik, jumlah = np.unique(y, return_counts=True)
    print(f"\n[ok] {len(X)} sampel disimpan ke {out}  (tangan tidak terdeteksi: {gagal})")
    print("     per huruf:", dict(zip(label_unik.tolist(), jumlah.tolist())))


if __name__ == "__main__":
    main()
