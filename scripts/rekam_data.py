"""
Rekam data isyarat SENDIRI lewat webcam (sangat disarankan!).

Merekam data dari anggota kelompok (beda orang, beda latar, beda cahaya)
adalah cara paling ampuh menaikkan akurasi saat demo.
Yang disimpan hanya landmark (angka), bukan video wajah -> lebih hemat
memori dan menjaga privasi (poin etika untuk laporan).

  python scripts/rekam_data.py --tipe huruf --label A --jumlah 60
  python scripts/rekam_data.py --tipe kata  --label HALO --jumlah 30
  python scripts/rekam_data.py --tipe huruf_gerak --label R --jumlah 20 --durasi 1.5

Kontrol di jendela kamera:
  SPASI  : mulai merekam (huruf: ambil sampel beruntun | kata: rekam 1 klip)
  Q/ESC  : selesai
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from core.landmarks import DetektorTangan, ada_tangan, gambar_kerangka


def tulis(img, teks, y, warna=(255, 255, 255), skala=0.7):
    cv2.putText(img, teks, (10, y), cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), 4)
    cv2.putText(img, teks, (10, y), cv2.FONT_HERSHEY_SIMPLEX, skala, warna, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tipe", choices=["huruf", "kata", "huruf_gerak"], required=True,
                    help="huruf_gerak = huruf sebagai klip gerak (mis. R jentik, J, Z)")
    ap.add_argument("--label", required=True, help="mis. A atau HALO / TERIMA_KASIH")
    ap.add_argument("--jumlah", type=int, default=40)
    ap.add_argument("--durasi", type=float, default=2.0, help="detik per klip kata")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--nama", default="anggota", help="nama perekam (dicatat di nama file)")
    args = ap.parse_args()

    label = args.label.upper().replace(" ", "_")
    folder = config.REKAMAN_DIR / args.tipe / label
    folder.mkdir(parents=True, exist_ok=True)
    sudah = len(list(folder.glob("*.npy")))

    cap = cv2.VideoCapture(args.kamera)
    if not cap.isOpened():
        sys.exit("[error] Kamera tidak bisa dibuka. Coba --kamera 1")
    det = DetektorTangan(mode="video")
    t0 = time.time()
    terekam, merekam, klip, t_mulai, frame_ke = 0, False, [], 0.0, 0

    while terekam < args.jumlah:
        ok, frame = cap.read()
        if not ok:
            break
        raw = det.deteksi(frame, int((time.time() - t0) * 1000))
        tampil = cv2.flip(gambar_kerangka(frame.copy(), raw), 1)
        frame_ke += 1

        if merekam:
            if args.tipe == "huruf":
                if ada_tangan(raw) and frame_ke % 3 == 0:
                    np.save(folder / f"{args.nama}_{sudah + terekam:04d}.npy", raw)
                    terekam += 1
            else:
                klip.append(raw)
                sisa = args.durasi - (time.time() - t_mulai)
                tulis(tampil, f"MEREKAM... {sisa:.1f}s", 110, (0, 0, 255), 1.0)
                if sisa <= 0:
                    seq = np.stack(klip)
                    if (~np.isnan(seq[:, :, 0, 0])).any(axis=1).sum() >= config.MIN_FRAME_BERTANGAN:
                        np.save(folder / f"{args.nama}_{sudah + terekam:04d}.npy", seq)
                        terekam += 1
                    merekam, klip = False, []

        tulis(tampil, f"{args.tipe.upper()} '{label}'  {terekam}/{args.jumlah}", 30)
        tulis(tampil, "SPASI = rekam | Q = keluar", 60, (200, 255, 200), 0.6)
        if not ada_tangan(raw):
            tulis(tampil, "Tangan tidak terlihat", 90, (0, 165, 255), 0.6)
        cv2.imshow("Rekam data BISINDO", tampil)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            if args.tipe == "huruf":
                merekam = not merekam
            elif not merekam:
                merekam, klip, t_mulai = True, [], time.time()

    cap.release()
    cv2.destroyAllWindows()
    det.tutup()
    print(f"[ok] {terekam} sampel baru disimpan di {folder}")


if __name__ == "__main__":
    main()
