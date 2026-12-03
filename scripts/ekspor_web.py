"""
LANGKAH 3 (versi web) - Ekspor model ke format JSON untuk aplikasi HTML (index.html).

Browser tidak bisa membaca file .joblib, jadi model dikonversi menjadi
models/model_alfabet.web.json dan models/model_kata.web.json. Aplikasi web
memuat file ini otomatis saat dibuka.

  # Latih MLP (StandardScaler + MLP) dari data/*.npz lalu ekspor (disarankan)
  python scripts/ekspor_web.py --tipe alfabet
  python scripts/ekspor_web.py --tipe kata

  # Pakai model .joblib yang SUDAH dilatih latih_model.py (hanya jika algoritmanya MLP atau KNN)
  python scripts/ekspor_web.py --tipe alfabet --dari-joblib

  # Rekaman di data/rekaman/<huruf|kata>/<LABEL>/*.npy (dari rekam_data.py atau tombol
  # "Unduh dataset" di web) OTOMATIS ikut dilatih. Bila data/*.npz belum ada, cukup rekaman saja.
  python scripts/ekspor_web.py --tipe kata --tanpa-rekaman   # abaikan data/rekaman

  # Ukuran lapisan tersembunyi bisa diatur (lebih kecil = file lebih ringan)
  python scripts/ekspor_web.py --tipe kata --hidden 128

Fitur yang dipakai SAMA dengan core/features.py (versi JS-nya ada di web/js/fitur.js),
jadi data/ dan alur siapkan_alfabet.py / siapkan_kata.py tetap dipakai apa adanya.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

FILE_WEB = {
    "alfabet": config.MODEL_DIR / "model_alfabet.web.json",
    "kata": config.MODEL_DIR / "model_kata.web.json",
}


def f32(a) -> dict:
    a = np.ascontiguousarray(np.asarray(a, dtype="<f4"))
    return {"dtype": "f32", "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def gabung_rekaman(tipe: str, npz_asal: Path | None, tujuan: Path) -> Path | None:
    """Gabungkan data/*.npz (bila ada) + data/rekaman/<tipe>/<LABEL>/*.npy ke satu file .npz sementara."""
    sub = "huruf" if tipe == "alfabet" else "kata"
    X, y, split = [], [], []
    ada_split = False
    if npz_asal and npz_asal.exists():
        d = np.load(npz_asal, allow_pickle=True)
        X += list(d["X"]); y += [str(v) for v in d["y"]]; split += [str(v) for v in d["split"]]
        ada_split = any(v == "test" for v in split) and any(v == "train" for v in split)
        print(f"[info] {npz_asal.name}: {len(y)} sampel")
    n_rekaman = {}
    for f in sorted((config.REKAMAN_DIR / sub).glob("*/*.npy")):
        a = np.load(f).astype(np.float32)
        if tipe == "alfabet" and a.shape != (2, 21, 3):
            continue
        if tipe == "kata" and (a.ndim != 4 or a.shape[1:] != (2, 21, 3)):
            continue
        X.append(a); y.append(f.parent.name.upper()); split.append("train" if ada_split else "none")
        n_rekaman[f.parent.name.upper()] = n_rekaman.get(f.parent.name.upper(), 0) + 1
    if tipe == "alfabet":
        # klip huruf (data/rekaman/huruf_gerak): klip yang diam ikut sebagai pose
        from core.features import muat_klip_huruf
        gerak, pose = muat_klip_huruf(config.REKAMAN_DIR / "huruf_gerak")
        for label, raw in pose:
            X.append(raw); y.append(label); split.append("train" if ada_split else "none")
        if pose or gerak:
            print(f"[info] data/rekaman/huruf_gerak: {len(pose)} pose dari klip diam, "
                  f"{len(gerak)} klip bergerak (dikenali langsung oleh aplikasi web dari gerakannya)")
    if n_rekaman:
        print(f"[info] data/rekaman/{sub}: " + ", ".join(f"{k}={v}" for k, v in sorted(n_rekaman.items())))
    if not y:
        return None
    label = sorted(set(y))
    if len(label) < 2:
        raise SystemExit(f"[error] Hanya ada 1 label ({label[0]}). Rekam minimal 2 label berbeda.")
    kecil = [l for l in label if y.count(l) < 2]
    if kecil:
        raise SystemExit(f"[error] Label {kecil} hanya punya 1 sampel. Rekam minimal 2 sampel per label (disarankan 20+).")
    if tipe == "alfabet":
        Xa = np.stack(X)
    else:
        Xa = np.empty(len(X), dtype=object)
        Xa[:] = X
    np.savez(tujuan, X=Xa, y=np.array(y), split=np.array(split))
    return tujuan


def latih_alfabet_v2(npz: Path, rasio_uji: float, n_aug: int = 4, k: int = 5) -> dict:
    """Alfabet: fitur versi 2 (core.features.fitur_frame_v2) + cermin + augmentasi, KNN tanpa scaler.
    Sama persis dengan pelatihan "Latih model alfabet" di browser."""
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from core.features import augmentasi, cermin, fitur_frame_v2

    d = np.load(npz, allow_pickle=True)
    X, y = d["X"], np.array([str(v) for v in d["y"]])
    rng = np.random.default_rng(42)

    def perbanyak(idx):
        F, Y = [], []
        for i in idx:
            v = [X[i], cermin(X[i])]
            for a in range(n_aug):
                v.append(augmentasi(v[a % 2], rng, sudut_maks=20, skala_maks=0.12, derau=0.005))
            F += [fitur_frame_v2(r) for r in v]
            Y += [y[i]] * len(v)
        return np.array(F), np.array(Y)

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=rasio_uji, stratify=y, random_state=42)
    Xtr, ytr = perbanyak(tr)
    knn = KNeighborsClassifier(k, weights="distance").fit(Xtr, ytr)
    Xte = np.array([fitur_frame_v2(X[i]) for i in te])
    Xte_c = np.array([fitur_frame_v2(cermin(X[i])) for i in te])
    akurasi = accuracy_score(y[te], knn.predict(Xte))
    akurasi_c = accuracy_score(y[te], knn.predict(Xte_c))
    print(f"[ok] KNN fitur v2 akurasi={akurasi:.3f} akurasi_tangan_dibalik={akurasi_c:.3f}")
    Xall, yall = perbanyak(idx)   # model akhir memakai semua data
    knn = KNeighborsClassifier(k, weights="distance").fit(Xall, yall)
    dim = Xall.shape[1]
    return {"format": "isyarat-web-model", "versi": 1, "tipe": "alfabet", "algoritma": "KNN", "k": k,
            "versi_fitur": 2, "kelas": [str(c) for c in knn.classes_], "dim": int(dim),
            "dibuat": datetime.now().isoformat(timespec="seconds"), "sumber": "scripts/ekspor_web.py",
            "akurasi": round(float(akurasi), 4), "akurasi_cermin": round(float(akurasi_c), 4),
            "scaler": {"mean": f32(np.zeros(dim)), "scale": f32(np.ones(dim))},
            "X": f32(knn._fit_X), "y": [int(v) for v in knn._y]}


def ekspor_pipeline(model, tipe: str, info: dict) -> dict:
    """Pipeline(StandardScaler, MLPClassifier | KNeighborsClassifier) -> dict JSON."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if not isinstance(model, Pipeline):
        raise SystemExit(f"[error] Model bertipe {type(model).__name__}; hanya Pipeline(StandardScaler, MLP/KNN) "
                         "yang bisa diekspor. Jalankan tanpa --dari-joblib untuk melatih MLP baru.")
    scaler, clf = model.steps[0][1], model.steps[-1][1]
    if not isinstance(scaler, StandardScaler):
        raise SystemExit("[error] Langkah pertama pipeline harus StandardScaler.")
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0) if scaler.scale_ is not None else np.ones_like(scaler.mean_)
    out = {
        "format": "isyarat-web-model", "versi": 1, "tipe": tipe,
        "kelas": [str(k) for k in clf.classes_], "dim": int(scaler.mean_.shape[0]),
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "scaler": {"mean": f32(scaler.mean_), "scale": f32(scale)}, **info,
    }
    if isinstance(clf, MLPClassifier):
        out.update(algoritma="MLP", aktivasi=clf.activation, lapisan=[
            {"n_in": int(W.shape[0]), "n_out": int(W.shape[1]), "W": f32(W), "b": f32(b)}
            for W, b in zip(clf.coefs_, clf.intercepts_)])
    elif isinstance(clf, KNeighborsClassifier):
        if clf.weights != "distance":
            print("[peringatan] KNN di browser memakai bobot jarak (weights='distance').")
        out.update(algoritma="KNN", k=int(clf.n_neighbors),
                   X=f32(clf._fit_X),  # sudah terstandardisasi oleh pipeline
                   y=[int(v) for v in clf._y])
    else:
        raise SystemExit(f"[error] Algoritma {type(clf).__name__} belum didukung di browser (pakai MLP/KNN).")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tipe", choices=["alfabet", "kata"], required=True)
    ap.add_argument("--dari-joblib", action="store_true", help="ekspor model .joblib yang sudah ada")
    ap.add_argument("--data", default=None, help="file .npz (default: dari config.py)")
    ap.add_argument("--augmentasi", type=int, default=None)
    ap.add_argument("--rasio-uji", type=float, default=0.25)
    ap.add_argument("--hidden", type=int, nargs="+", default=None,
                    help="ukuran lapisan tersembunyi MLP (default alfabet 256 128, kata 192)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tanpa-rekaman", action="store_true", help="jangan ikutkan data/rekaman")
    ap.add_argument("--fitur-lama", action="store_true",
                    help="alfabet: pakai fitur versi 1 + MLP (default: fitur versi 2 + KNN, lebih akurat saat live)")
    args = ap.parse_args()
    out_path = Path(args.out) if args.out else FILE_WEB[args.tipe]

    if args.dari_joblib:
        import joblib
        sumber = config.FILE_MODEL_ALFABET if args.tipe == "alfabet" else config.FILE_MODEL_KATA
        bundle = joblib.load(sumber)
        data = ekspor_pipeline(bundle["model"], args.tipe, {"sumber": str(sumber.name)})
    else:
        from sklearn.metrics import accuracy_score
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from latih_model import siapkan_alfabet, siapkan_kata

        if args.augmentasi is None:
            args.augmentasi = 10 if args.tipe == "alfabet" else 4
        hidden = tuple(args.hidden or ((256, 128) if args.tipe == "alfabet" else (192,)))
        rng = np.random.default_rng(42)
        print(f"[info] Menyiapkan data {args.tipe} ...")
        asal = Path(args.data) if args.data else (config.FILE_ALFABET_NPZ if args.tipe == "alfabet" else config.FILE_KATA_NPZ)
        if not args.tanpa_rekaman:
            import tempfile
            gabungan = gabung_rekaman(args.tipe, asal, Path(tempfile.gettempdir()) / f"isyarat_gabungan_{args.tipe}.npz")
            if gabungan is None:
                raise SystemExit(f"[error] Tidak ada data: {asal} belum ada dan data/rekaman/"
                                 f"{'huruf' if args.tipe == 'alfabet' else 'kata'}/ kosong.")
            args.data = str(gabungan)
            yy = np.load(gabungan, allow_pickle=True)["y"]
            args.rasio_uji = min(0.5, max(args.rasio_uji, (len(set(yy.tolist())) + 0.5) / len(yy)))
        if args.tipe == "alfabet" and not args.fitur_lama:
            data = latih_alfabet_v2(Path(args.data or asal), args.rasio_uji)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(data, separators=(",", ":")))
            print(f"[ok] Model web disimpan ke {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
            return
        siapkan = siapkan_alfabet if args.tipe == "alfabet" else siapkan_kata
        Xtr, ytr, Xte, yte, Xte_c = siapkan(args, rng)
        print(f"[info] latih {len(Xtr)} | uji {len(Xte)} | kelas {len(set(ytr.tolist()))} | dimensi {Xtr.shape[1]}")
        model = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=hidden, max_iter=600, early_stopping=len(Xtr) > 200, random_state=42))
        t0 = time.time()
        model.fit(Xtr, ytr)
        akurasi = accuracy_score(yte, model.predict(Xte))
        akurasi_c = accuracy_score(yte, model.predict(Xte_c))
        print(f"[ok] MLP{hidden} akurasi={akurasi:.3f} akurasi_cermin={akurasi_c:.3f} ({time.time() - t0:.1f}s)")
        data = ekspor_pipeline(model, args.tipe, {
            "sumber": "scripts/ekspor_web.py", "akurasi": round(float(akurasi), 4),
            "akurasi_cermin": round(float(akurasi_c), 4), "n_latih": int(len(Xtr))})
        config.REPORT_DIR.mkdir(exist_ok=True)
        (config.REPORT_DIR / f"web_{args.tipe}.json").write_text(json.dumps(
            {"algoritma": f"MLP{hidden}", "akurasi": data["akurasi"], "akurasi_cermin": data["akurasi_cermin"]}, indent=2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"[ok] Model web disimpan ke {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    print("     Buka ulang aplikasi web; model dimuat otomatis.")


if __name__ == "__main__":
    main()
