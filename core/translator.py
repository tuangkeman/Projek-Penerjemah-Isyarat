"""
Penghubung antara model ML (persepsi) dan sistem berbasis pengetahuan (penalaran).

Alur per frame kamera:
  landmark tangan -> model ML -> (prediksi, confidence)
  -> fakta di memori kerja (jeda, lama_stabil, ...)
  -> mesin inferensi forward chaining -> huruf/kata/kalimat + penjelasan
"""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np

import config
from core.features import fitur_frame, fitur_sekuens, telapak_terbuka
from core.inference import MesinInferensi, memori_awal
from core.kb import BasisPengetahuan
from core.landmarks import ada_tangan


class ModelIsyarat:
    def __init__(self, path: Path):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.tipe = bundle["tipe"]
        self.algoritma = bundle.get("algoritma", "?")
        self.kelas = np.array(self.model.classes_)

    def prediksi(self, fitur: np.ndarray):
        p = self.model.predict_proba(fitur.reshape(1, -1))[0]
        urut = np.argsort(p)[::-1][:3]
        top3 = [(str(self.kelas[i]), float(p[i])) for i in urut]
        return top3[0][0], top3[0][1], top3


def muat_model(path: Path) -> ModelIsyarat | None:
    try:
        return ModelIsyarat(path) if Path(path).exists() else None
    except Exception as e:
        print(f"[peringatan] gagal memuat {path}: {e}. Latih ulang model.")
        return None


class Penerjemah:
    def __init__(self, kb: BasisPengetahuan | None = None,
                 model_alfabet: ModelIsyarat | None = None,
                 model_kata: ModelIsyarat | None = None,
                 mode: str = "alfabet"):
        self.kb = kb or BasisPengetahuan()
        self.mesin = MesinInferensi(self.kb)
        self.model_alfabet = model_alfabet
        self.model_kata = model_kata
        self.lock = threading.RLock()
        self.reset(mode)

    def reset(self, mode: str | None = None):
        with getattr(self, "lock", threading.RLock()):
            mode = mode or getattr(self, "wm", {}).get("mode", "alfabet")
            self.wm = memori_awal(mode)
            self.log = deque(maxlen=40)
            self.top3 = []
            self._t_tangan = None
            self._t_mulai_stabil = None
            self._label_sebelum = None
            self._buffer = deque()
            self._hitung_frame = 0
            self._stabil_kata = 0

    def set_mode(self, mode: str):
        with self.lock:
            if mode != self.wm["mode"]:
                self.wm["mode"] = mode
                self.wm["terakhir_dikonfirmasi"] = None
                self._buffer.clear()
                self._stabil_kata = 0
                self._label_sebelum = None

    def proses(self, raw: np.ndarray, t: float | None = None) -> dict:
        """Proses 1 frame landmark. t = waktu (detik)."""
        t = time.time() if t is None else t
        with self.lock:
            wm = self.wm
            tangan = ada_tangan(raw)
            wm["tangan_ada"] = tangan
            wm["status"] = ""
            if tangan:
                self._t_tangan = t
                wm["jeda"] = 0.0
            else:
                wm["jeda"] = 0.0 if self._t_tangan is None else t - self._t_tangan

            if wm["mode"] == "alfabet":
                self._persepsi_alfabet(raw, tangan, t)
            else:
                self._persepsi_kata(raw, tangan, t)

            jejak = self.mesin.jalankan(wm)
            self._catat(jejak, t)
            if wm["reset_stabil"]:
                wm["reset_stabil"] = False
                self._t_mulai_stabil = t
                self._stabil_kata = 0
                if wm["mode"] == "kata":
                    self._buffer.clear()
            return self.snapshot()

    def _persepsi_alfabet(self, raw, tangan, t):
        wm = self.wm
        if not tangan or self.model_alfabet is None:
            wm["prediksi"], wm["confidence"], wm["lama_stabil"] = None, 0.0, 0.0
            self._label_sebelum, self.top3 = None, []
            return
        if telapak_terbuka(raw):
            wm["prediksi"], wm["confidence"], wm["lama_stabil"] = None, 0.0, 0.0
            wm["status"] = "bentuk tangan tidak dikenali sebagai huruf"
            self._label_sebelum, self.top3 = None, []
            return
        label, conf, self.top3 = self.model_alfabet.prediksi(fitur_frame(raw))
        if conf < self.kb.parameter["ambang_huruf"]:
            wm["prediksi"], wm["confidence"], wm["lama_stabil"] = None, conf, 0.0
            wm["status"] = f"Kepercayaan belum memenuhi batas ({conf * 100:.0f}%)"
            self._label_sebelum = None
            return
        if len(self.top3) > 1 and conf - self.top3[1][1] < 0.08:
            wm["prediksi"], wm["confidence"], wm["lama_stabil"] = None, conf, 0.0
            wm["status"] = "Bentuk tangan memerlukan validasi"
            self._label_sebelum = None
            return
        if label != self._label_sebelum or conf < self.kb.parameter["ambang_min"]:
            self._t_mulai_stabil = t
        self._label_sebelum = label
        wm["prediksi"], wm["confidence"] = label, conf
        wm["lama_stabil"] = t - self._t_mulai_stabil

    def _persepsi_kata(self, raw, tangan, t):
        wm = self.wm
        self._buffer.append((t, raw))
        while self._buffer and t - self._buffer[0][0] > config.JENDELA_KATA_DETIK:
            self._buffer.popleft()
        self._hitung_frame += 1
        if not tangan or self.model_kata is None:
            wm["prediksi"], wm["confidence"], wm["lama_stabil"] = None, 0.0, 0
            self._stabil_kata, self._label_sebelum, self.top3 = 0, None, []
            if wm["jeda"] >= 0.3:
                self._buffer.clear()
            return
        bertangan = [w for w, r in self._buffer if ada_tangan(r)]
        if t - bertangan[0] < config.MIN_DURASI_KATA_DETIK:
            return
        if self._hitung_frame % config.PREDIKSI_KATA_TIAP:
            return
        f = fitur_sekuens(np.stack([r for _, r in self._buffer]))
        if f is None:
            return
        label, conf, self.top3 = self.model_kata.prediksi(f)
        if label == self._label_sebelum and conf >= self.kb.parameter["ambang_min"]:
            self._stabil_kata += 1
        else:
            self._stabil_kata = 1
        self._label_sebelum = label
        wm["prediksi"], wm["confidence"], wm["lama_stabil"] = label, conf, self._stabil_kata

    def selesaikan(self, t: float | None = None) -> dict:
        """Paksa akhir kalimat (tombol 'Selesai' / akhir video)."""
        t = time.time() if t is None else t
        with self.lock:
            self.wm.update({"tangan_ada": False, "prediksi": None, "confidence": 0.0, "jeda": 999.0})
            self._catat(self.mesin.jalankan(self.wm), t)
            return self.snapshot()

    def hapus_terakhir(self):
        with self.lock:
            if self.wm["buffer_huruf"]:
                self.wm["buffer_huruf"] = self.wm["buffer_huruf"][:-1]
            elif self.wm["daftar_kata"]:
                self.wm["daftar_kata"] = self.wm["daftar_kata"][:-1]
                self.wm["kalimat_final"] = False
                self.wm["kalimat"] = ""

    def terapkan_koreksi(self):
        """Ganti kata ejaan terakhir dengan saran koreksi lalu susun ulang kalimat."""
        with self.lock:
            sk = self.wm.get("saran_koreksi")
            if not sk:
                return
            for tok in reversed(self.wm["daftar_kata"]):
                if tok["id"] == "EJAAN":
                    tok.update({"teks": sk["saran"], "kelas_kata": "kata_eja"})
                    break
            self.wm["saran_koreksi"] = None
            if self.wm["kalimat_final"]:
                self.wm["kalimat"], _ = self.mesin.penyusun.susun(self.wm["daftar_kata"])

    def _catat(self, jejak, t):
        for j in jejak:
            if j["aturan"] not in ("R99", "R01", "R02"):
                self.log.append({"t": t, **j})

    def snapshot(self) -> dict:
        with self.lock:
            return self._snapshot()

    def _snapshot(self) -> dict:
        wm = self.wm
        return {
            "mode": wm["mode"], "tangan_ada": wm["tangan_ada"],
            "prediksi": wm["prediksi"], "confidence": wm["confidence"], "top3": list(self.top3),
            "lama_stabil": wm["lama_stabil"], "status": wm["status"],
            "buffer_huruf": wm["buffer_huruf"],
            "daftar_kata": [t["teks"] for t in wm["daftar_kata"]],
            "glosa": [t["id"] if t["id"] != "EJAAN" else t["teks"].upper() for t in wm["daftar_kata"]],
            "kalimat": wm["kalimat"], "kalimat_final": wm["kalimat_final"],
            "riwayat": list(wm["riwayat"]), "peringatan": list(wm["peringatan"]),
            "saran": wm["saran"], "saran_koreksi": wm["saran_koreksi"],
            "log": list(self.log),
        }


def simulasi(urutan: list[str], kb: BasisPengetahuan | None = None) -> tuple[dict, list[dict]]:
    """Jalankan mesin inferensi ASLI tanpa kamera, dengan urutan isyarat sempurna.
    Contoh: simulasi(["NAMA", "SAYA", "B", "U", "D", "I"])"""
    kb = kb or BasisPengetahuan()
    p = Penerjemah(kb)
    semua = []
    t = 0.0
    for id_ in urutan:
        f = kb.frame(id_)
        if f is None:
            raise ValueError(f"Isyarat '{id_}' tidak ada di basis pengetahuan")
        mode = "alfabet" if f["tipe"] == "huruf" else "kata"
        if mode != p.wm["mode"]:

            t += kb.parameter["jeda_kata_detik"] + 0.1
            p.wm.update({"tangan_ada": False, "prediksi": None, "jeda": kb.parameter["jeda_kata_detik"] + 0.1})
            semua += p.mesin.jalankan(p.wm)
            p.set_mode(mode)
        p.wm.update({"tangan_ada": True, "prediksi": id_, "confidence": 1.0,
                     "lama_stabil": 99.0, "jeda": 0.0})
        semua += p.mesin.jalankan(p.wm)
        p.wm.update({"tangan_ada": False, "prediksi": None, "confidence": 0.0,
                     "jeda": kb.parameter["reset_isyarat_detik"] + 0.05})
        semua += p.mesin.jalankan(p.wm)
    p.wm.update({"jeda": 999.0})
    semua += p.mesin.jalankan(p.wm)
    semua += p.mesin.jalankan(p.wm)
    return p.snapshot(), [j for j in semua if j["aturan"] not in ("R99", "R01")]
