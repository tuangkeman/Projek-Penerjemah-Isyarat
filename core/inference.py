"""
MESIN INFERENSI - Forward Chaining atas aturan produksi (kb/aturan.json)
dan penyusun kalimat berbasis aturan (kb/aturan_kalimat.json).

Komponen sistem pakar klasik:
  * Basis pengetahuan  : kb/*.json (frame isyarat + aturan IF-THEN)
  * Memori kerja (WM)  : dict berisi fakta saat ini (prediksi model, jeda, ejaan, ...)
  * Mesin inferensi    : siklus match -> resolusi konflik -> act
  * Fasilitas penjelas : `jejak` (trace) aturan yang menyala + alasannya
"""
from __future__ import annotations

import operator
import re
from copy import deepcopy

from core.kb import BasisPengetahuan

_OP = {
    "==": operator.eq, "!=": operator.ne, ">": operator.gt,
    ">=": operator.ge, "<": operator.lt, "<=": operator.le,
}


def memori_awal(mode: str = "alfabet") -> dict:
    return {
        "mode": mode, "tangan_ada": False, "prediksi": None, "confidence": 0.0,
        "lama_stabil": 0.0, "jeda": 0.0, "terakhir_dikonfirmasi": None,
        "isyarat_baru": None, "buffer_huruf": "", "daftar_kata": [],
        "kata_ejaan": None, "saran_koreksi": None, "kalimat": "", "kalimat_final": False,
        "riwayat": [], "peringatan": [], "saran": None, "status": "",
        "reset_stabil": False,
    }


def _ada(v) -> bool:
    return v is not None and v != "" and v != [] and v is not False


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class MesinInferensi:
    def __init__(self, kb: BasisPengetahuan, maks_siklus: int = 50):
        self.kb = kb
        self.maks_siklus = maks_siklus
        self.penyusun = PenyusunKalimat(kb)
        self.aturan = sorted(kb.aturan, key=lambda r: -r.get("prioritas", 0))

    def _nilai_kondisi(self, k: dict, wm: dict):
        if "slot" in k:
            f = self.kb.frame(wm.get(k["dari"]))
            return f.get(k["slot"]) if f else None
        return wm.get(k["fakta"])

    def cocok_kondisi(self, k: dict, wm: dict) -> bool:
        v = self._nilai_kondisi(k, wm)
        op = k["op"]
        if op == "ada":
            return _ada(v)
        if op == "tidak_ada":
            return not _ada(v)
        if op == "tidak_di_leksikon":
            return _ada(v) and str(v).lower() not in self.kb.leksikon
        if op == "di_leksikon":
            return _ada(v) and str(v).lower() in self.kb.leksikon
        if "nilai_param" in k:
            target = self.kb.parameter[k["nilai_param"]]
        elif "nilai_fakta" in k:
            target = wm.get(k["nilai_fakta"])
        else:
            target = k.get("nilai")
        if op in ("in", "not_in"):
            hasil = v in (target or [])
            return hasil if op == "in" else not hasil
        if op in ("==", "!="):
            return _OP[op](v, target)
        if v is None or target is None:
            return False
        return _OP[op](v, target)

    def cocok(self, aturan: dict, wm: dict) -> bool:
        return all(self.cocok_kondisi(k, wm) for k in aturan["jika"])

    def jalankan(self, wm: dict) -> list[dict]:
        """Forward chaining sampai tidak ada aturan baru yang cocok.
        Mengubah `wm` secara langsung dan mengembalikan jejak penalaran."""
        jejak, sudah = [], set()
        for _ in range(self.maks_siklus):
            konflik = [r for r in self.aturan if r["id"] not in sudah and self.cocok(r, wm)]
            if not konflik:
                break
            r = konflik[0]
            sudah.add(r["id"])
            catatan = []
            for aksi in r["maka"]:
                catatan += self._aksi(aksi, wm) or []
            jejak.append({"aturan": r["id"], "nama": r["nama"],
                          "penjelasan": r.get("penjelasan", ""), "detail": catatan,
                          "konflik": [x["id"] for x in konflik]})
        return jejak

    def _aksi(self, a: dict, wm: dict) -> list[str]:
        jenis = a["aksi"]
        frame = self.kb.frame(wm.get("isyarat_baru"))
        if jenis == "set":
            wm[a["fakta"]] = a.get("nilai")
            return [f"{a['fakta']} = {a.get('nilai')!r}"]
        if jenis == "konfirmasi_isyarat":
            wm["isyarat_baru"] = wm["prediksi"]
            wm["terakhir_dikonfirmasi"] = wm["prediksi"]
            wm["reset_stabil"] = True
            return [f"isyarat '{wm['prediksi']}' dikonfirmasi (conf={wm['confidence']:.2f})"]
        if jenis == "tambah_huruf":
            if wm.get("kalimat_final"):
                self._mulai_kalimat_baru(wm)
            wm["buffer_huruf"] += frame["teks"].upper()
            wm["kata_ejaan"], wm["saran_koreksi"] = None, None
            return [f"ejaan sekarang: {wm['buffer_huruf']}"]
        if jenis == "tambah_kata":
            self._tambah_token(wm, {"id": frame["id"], "teks": frame["teks"],
                                    "kelas_kata": frame.get("kelas_kata"),
                                    "kategori": frame.get("kategori")})
            return [f"daftar kata: {[t['id'] for t in wm['daftar_kata']]}"]
        if jenis == "bentuk_kata_ejaan":
            kata = wm["buffer_huruf"]
            dikenal = kata.lower() in self.kb.leksikon
            self._tambah_token(wm, {"id": "EJAAN", "teks": kata.lower() if dikenal else kata.capitalize(),
                                    "kelas_kata": "kata_eja" if dikenal else "nama_diri",
                                    "kategori": "ejaan"})
            wm["buffer_huruf"], wm["kata_ejaan"] = "", kata
            return [f"ejaan '{kata}' menjadi kata"]
        if jenis == "saran_koreksi":
            kata = wm["kata_ejaan"].lower()
            wm["kata_ejaan"] = None
            terbaik = min(self.kb.leksikon, key=lambda w: (levenshtein(kata, w), w), default=None)
            jarak = levenshtein(kata, terbaik) if terbaik else 99
            if terbaik and jarak <= max(1, len(kata) // 3):
                wm["saran_koreksi"] = {"asli": kata, "saran": terbaik, "jarak": jarak}
                return [f"mungkin maksudnya '{terbaik}' (jarak {jarak})"]
            wm["saran_koreksi"] = None
            return ["tidak ada kata mirip; dianggap nama diri"]
        if jenis == "peringatan":
            pesan = a["pesan"].format(**(frame or {}))
            wm["peringatan"] = (wm["peringatan"] + [pesan])[-5:]
            return [pesan]
        if jenis == "saran_respon":
            wm["saran"] = frame.get("saran_respon")
            return [f"saran: {wm['saran']}"]
        if jenis == "susun_kalimat":
            kalimat, jejak_k = self.penyusun.susun(wm["daftar_kata"])
            wm["kalimat"], wm["kalimat_final"] = kalimat, True
            return [f"{j['aturan']}: {j['nama']}" for j in jejak_k] + [f"kalimat: {kalimat}"]
        raise ValueError(f"Aksi tidak dikenal: {jenis}")

    def _mulai_kalimat_baru(self, wm):
        if wm.get("kalimat"):
            wm["riwayat"] = (wm["riwayat"] + [wm["kalimat"]])[-20:]
        wm["daftar_kata"], wm["kalimat"], wm["kalimat_final"] = [], "", False

    def _tambah_token(self, wm, token):
        if wm.get("kalimat_final"):
            self._mulai_kalimat_baru(wm)
        wm["daftar_kata"] = wm["daftar_kata"] + [token]


class PenyusunKalimat:
    """Mengubah daftar glosa (token) menjadi kalimat Bahasa Indonesia."""

    def __init__(self, kb: BasisPengetahuan):
        self.kb = kb
        self.aturan = kb.aturan_kalimat

    @staticmethod
    def _cocok_elemen(el: str, tok: dict) -> bool:
        if el == "?":
            return True
        if el.startswith("@"):
            return tok.get("kelas_kata") == el[1:]
        if el.startswith("#"):
            return tok.get("kategori") == el[1:]
        return tok.get("id") == el

    def _cocok_penuh(self, pola, tokens):
        """Cocokkan seluruh daftar token; '*' = satu atau lebih token.
        Return list tangkapan per elemen pola atau None."""
        def rek(i, j):
            if i == len(pola):
                return [] if j == len(tokens) else None
            if pola[i] == "*":
                for k in range(j + 1, len(tokens) + 1):
                    sisa = rek(i + 1, k)
                    if sisa is not None:
                        return [tokens[j:k]] + sisa
                return None
            if j < len(tokens) and self._cocok_elemen(pola[i], tokens[j]):
                sisa = rek(i + 1, j + 1)
                if sisa is not None:
                    return [[tokens[j]]] + sisa
            return None
        return rek(0, 0)

    def _cari_sub(self, pola, tokens):
        n = len(pola)
        for s in range(len(tokens) - n + 1):
            if all(self._cocok_elemen(p, t) for p, t in zip(pola, tokens[s:s + n])):
                return s
        return None

    @staticmethod
    def _teks(toks):
        return " ".join(t["teks"] for t in toks)

    def susun(self, tokens: list[dict]) -> tuple[str, list[dict]]:
        tokens = deepcopy(tokens)
        jejak = []
        if not tokens:
            return "", jejak

        for r in [a for a in self.aturan if a["jenis"] == "gabung"]:
            while (s := self._cari_sub(r["pola"], tokens)) is not None:
                bagian = tokens[s:s + len(r["pola"])]
                teks = r["teks"]
                for i, t in enumerate(bagian, 1):
                    teks = teks.replace("{%d}" % i, t["teks"])
                baru = {"id": "_".join(t["id"] for t in bagian), "teks": teks,
                        "kelas_kata": r.get("kelas_kata"),
                        "kategori": bagian[0].get("kategori")}
                tokens[s:s + len(bagian)] = [baru]
                jejak.append({"aturan": r["id"], "nama": r["nama"]})

        for r in [a for a in self.aturan if a["jenis"] == "pola_kalimat"]:
            tangkap = self._cocok_penuh(r["pola"], tokens)
            if tangkap is not None:
                kal = r["kalimat"]
                for i, toks in enumerate(tangkap, 1):
                    kal = kal.replace("{%d}" % i, self._teks(toks))
                jejak.append({"aturan": r["id"], "nama": r["nama"]})
                return kal, jejak

        for _ in range(20):
            berubah = False
            for r in [a for a in self.aturan if a["jenis"] == "tukar"]:
                s = self._cari_sub(r["pola"], tokens)
                if s is not None:
                    bagian = tokens[s:s + len(r["pola"])]
                    tokens[s:s + len(bagian)] = [bagian[i - 1] for i in r["urutan_baru"]]
                    jejak.append({"aturan": r["id"], "nama": r["nama"]})
                    berubah = True
            if not berubah:
                break

        kal = self._teks(tokens).strip()
        kal = kal[:1].upper() + kal[1:]
        for r in [a for a in self.aturan if a["jenis"] == "tanda_baca"]:
            syarat = r["syarat"]
            if syarat == "*" or any(self._cocok_elemen(syarat, t) for t in tokens):
                kal += r["tanda"]
                jejak.append({"aturan": r["id"], "nama": r["nama"]})
                break
        return kal, jejak
