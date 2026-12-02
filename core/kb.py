"""Memuat basis pengetahuan (folder kb/) ke memori."""
from __future__ import annotations

import json
from pathlib import Path

import config


class BasisPengetahuan:
    def __init__(self, folder: Path = config.KB_DIR):
        folder = Path(folder)
        isyarat = json.loads((folder / "isyarat.json").read_text(encoding="utf-8"))
        aturan = json.loads((folder / "aturan.json").read_text(encoding="utf-8"))
        kalimat = json.loads((folder / "aturan_kalimat.json").read_text(encoding="utf-8"))

        self.frames: dict[str, dict] = {f["id"]: f for f in isyarat["isyarat"]}
        self.aturan: list[dict] = aturan["aturan"]
        self.parameter: dict = dict(aturan["parameter"])
        self.aturan_kalimat: list[dict] = kalimat["aturan"]

        self.leksikon: set[str] = set()
        p = folder / "leksikon.txt"
        if p.exists():
            for baris in p.read_text(encoding="utf-8").splitlines():
                baris = baris.strip().lower()
                if baris and not baris.startswith("#"):
                    self.leksikon.add(baris)

        for f in self.frames.values():
            if f["tipe"] == "kata":
                self.leksikon.update(f["teks"].lower().split())

    def frame(self, id_isyarat: str | None) -> dict | None:
        if not id_isyarat:
            return None
        return self.frames.get(id_isyarat)

    def daftar(self, tipe: str | None = None) -> list[dict]:
        return [f for f in self.frames.values() if tipe is None or f["tipe"] == tipe]
