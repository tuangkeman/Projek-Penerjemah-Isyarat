"""
LANGKAH 2 - Melatih model pengenal isyarat.

  python scripts/latih_model.py --tipe alfabet
  python scripts/latih_model.py --tipe kata

Beberapa algoritma dibandingkan (Random Forest, SVM, KNN, MLP) lalu yang
akurasinya paling tinggi pada data uji disimpan ke folder models/.
Laporan (akurasi, classification report, confusion matrix) disimpan ke
folder reports/ dan bisa langsung dipakai untuk laporan/presentasi.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from core.features import (augmentasi, cermin, fitur_frame, fitur_sekuens)

VERSI_FITUR = 2


def kandidat_model(n_sampel: int):
    return {
        "RandomForest": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=42,
                                               class_weight="balanced"),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=42,
                                           class_weight="balanced"),
        "SVM": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(C=10, gamma="scale", class_weight="balanced", random_state=42), cv=3)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128),
                                                             max_iter=600, early_stopping=n_sampel > 200,
                                                             random_state=42)),
    }



def siapkan_alfabet(args, rng):
    d = np.load(args.data or config.FILE_ALFABET_NPZ, allow_pickle=True)
    X_raw, y, split = d["X"], d["y"], d["split"]
    idx_tr, idx_te = pisah(y, split, args.rasio_uji)

    def ke_fitur(raws):
        return np.stack([fitur_frame(r) for r in raws])

    Xtr, ytr = [], []
    for i in idx_tr:
        r = X_raw[i]
        varian = [r, cermin(r)]
        for _ in range(args.augmentasi):
            varian.append(augmentasi(varian[rng.integers(2)], rng))
        Xtr += varian
        ytr += [y[i]] * len(varian)
    Xte = ke_fitur(X_raw[idx_te])
    Xte_cermin = ke_fitur([cermin(r) for r in X_raw[idx_te]])
    return ke_fitur(Xtr), np.array(ytr), Xte, y[idx_te], Xte_cermin



def potong_waktu(seq, rng):
    """Augmentasi temporal: potong sedikit awal/akhir (meniru jendela real-time)."""
    n = len(seq)
    if n < 10:
        return seq
    a = rng.integers(0, max(1, int(n * 0.15)))
    b = n - rng.integers(0, max(1, int(n * 0.15)))
    return seq[a:b]


def siapkan_kata(args, rng):
    d = np.load(args.data or config.FILE_KATA_NPZ, allow_pickle=True)
    seqs, y, split = d["X"], d["y"], d["split"]
    idx_tr, idx_te = pisah(y, split, args.rasio_uji)

    Xtr, ytr = [], []
    for i in idx_tr:
        s = seqs[i]
        varian = [s, cermin(s)]
        for _ in range(args.augmentasi):
            v = varian[rng.integers(2)]
            varian.append(augmentasi(potong_waktu(v, rng), rng, sudut_maks=10))
        for v in varian:
            f = fitur_sekuens(v)
            if f is not None:
                Xtr.append(f)
                ytr.append(y[i])
    Xte, yte, Xte_c = [], [], []
    for i in idx_te:
        f, fc = fitur_sekuens(seqs[i]), fitur_sekuens(cermin(seqs[i]))
        if f is not None and fc is not None:
            Xte.append(f)
            Xte_c.append(fc)
            yte.append(y[i])
    return np.stack(Xtr), np.array(ytr), np.stack(Xte), np.array(yte), np.stack(Xte_c)


def pisah(y, split, rasio):
    idx = np.arange(len(y))
    if (split == "test").any() and (split == "train").any():
        return idx[split == "train"], idx[split == "test"]
    tr, te = train_test_split(idx, test_size=rasio, stratify=y, random_state=42)
    return tr, te


def simpan_confusion(cm, labels, path, judul):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.35), max(5, n * 0.32)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(judul)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tipe", choices=["alfabet", "kata"], required=True)
    ap.add_argument("--augmentasi", type=int, default=None,
                    help="jumlah sampel augmentasi per data (default alfabet 10, kata 4)")
    ap.add_argument("--data", default=None, help="file .npz (default: dari config.py)")
    ap.add_argument("--out", default=None, help="file model keluaran (default: folder models/)")
    ap.add_argument("--rasio-uji", type=float, default=0.25)
    ap.add_argument("--model", nargs="*", default=None,
                    help="batasi algoritma, mis. --model RandomForest SVM")
    args = ap.parse_args()
    if args.augmentasi is None:
        args.augmentasi = 10 if args.tipe == "alfabet" else 4
    rng = np.random.default_rng(42)

    print(f"[info] Menyiapkan data {args.tipe} ...")
    if args.tipe == "alfabet":
        Xtr, ytr, Xte, yte, Xte_c = siapkan_alfabet(args, rng)
        out = config.FILE_MODEL_ALFABET
    else:
        Xtr, ytr, Xte, yte, Xte_c = siapkan_kata(args, rng)
        out = config.FILE_MODEL_KATA
    out = Path(args.out) if args.out else out
    labels = sorted(set(ytr.tolist()))
    print(f"[info] latih: {len(Xtr)} sampel (termasuk augmentasi) | uji: {len(Xte)} | "
          f"kelas: {len(labels)} | dimensi fitur: {Xtr.shape[1]}")

    hasil, terbaik = {}, None
    for nama, model in kandidat_model(len(Xtr)).items():
        if args.model and nama not in args.model:
            continue
        t0 = time.time()
        model.fit(Xtr, ytr)
        t_latih = time.time() - t0
        t0 = time.time()
        pred = model.predict(Xte)
        ms_per = (time.time() - t0) / max(1, len(Xte)) * 1000
        akurasi = accuracy_score(yte, pred)
        akurasi_cermin = accuracy_score(yte, model.predict(Xte_c))
        hasil[nama] = {"akurasi": round(akurasi, 4), "akurasi_cermin": round(akurasi_cermin, 4),
                       "detik_latih": round(t_latih, 1), "ms_per_prediksi": round(ms_per, 3)}
        print(f"  {nama:<12} akurasi={akurasi:.3f}  akurasi_tangan_dibalik={akurasi_cermin:.3f}  "
              f"latih={t_latih:.1f}s  prediksi={ms_per:.2f}ms")
        skor = (akurasi + akurasi_cermin) / 2
        if terbaik is None or skor > terbaik[0]:
            terbaik = (skor, nama, model, pred)

    _, nama, model, pred = terbaik
    print(f"\n[ok] Model terbaik: {nama}")
    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "labels": labels, "tipe": args.tipe, "algoritma": nama,
                 "versi_fitur": VERSI_FITUR, "panjang_sekuens": config.PANJANG_SEKUENS},
                out, compress=3)
    print(f"     disimpan ke {out}")

    config.REPORT_DIR.mkdir(exist_ok=True)
    laporan = classification_report(yte, pred, zero_division=0)
    (config.REPORT_DIR / f"laporan_{args.tipe}.txt").write_text(
        f"Model terbaik: {nama}\n\nPerbandingan:\n{json.dumps(hasil, indent=2)}\n\n{laporan}")
    (config.REPORT_DIR / f"perbandingan_{args.tipe}.json").write_text(json.dumps(hasil, indent=2))
    cm = confusion_matrix(yte, pred, labels=labels)
    simpan_confusion(cm, labels, config.REPORT_DIR / f"confusion_{args.tipe}.png",
                     f"Confusion matrix {args.tipe} ({nama})")
    print(f"     laporan & confusion matrix di folder {config.REPORT_DIR}/")


if __name__ == "__main__":
    main()
