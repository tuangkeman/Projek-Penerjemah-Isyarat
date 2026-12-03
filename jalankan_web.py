"""
Jalankan aplikasi web Penerjemah Isyarat (index.html) di komputer ini.

  python jalankan_web.py              # http://localhost:8000  (kamera OK di komputer ini)
  python jalankan_web.py --https      # https://<IP-LAN>:8443  (agar bisa dibuka dari HP di Wi-Fi yang sama)
  python jalankan_web.py --port 9000

Hanya memakai pustaka standar Python (tidak perlu pip install).
Browser hanya mengizinkan kamera di https:// atau http://localhost, karena itu
mode --https membuat sertifikat self-signed (butuh perintah `openssl`).
Saat dibuka dari HP, browser akan memperingatkan sertifikat: pilih
"Lanjutkan / Advanced > Proceed".
"""
from __future__ import annotations

import argparse
import ast
import base64
import functools
import json
import http.server
import socket
import ssl
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERT = ROOT / ".sertifikat"
REKAMAN = ROOT / "data" / "rekaman"
INDEKS = REKAMAN / "rekaman_web.json"


def baca_npy(path: Path):
    """Baca .npy float32 tanpa numpy -> (shape, bytes data)."""
    b = path.read_bytes()
    if b[:6] != b"\x93NUMPY":
        raise ValueError("bukan file .npy")
    if b[6] == 1:
        hlen, mulai = int.from_bytes(b[8:10], "little"), 10
    else:
        hlen, mulai = int.from_bytes(b[8:12], "little"), 12
    h = ast.literal_eval(b[mulai:mulai + hlen].decode("latin1"))
    if h["descr"] not in ("<f4", "=f4") or h["fortran_order"]:
        raise ValueError(f"format {h['descr']} belum didukung (harus float32)")
    return tuple(h["shape"]), b[mulai + hlen:]


def buat_indeks_rekaman() -> dict:
    """Kumpulkan data/rekaman/<huruf|kata|huruf_gerak>/<LABEL>/*.npy menjadi satu JSON untuk aplikasi web."""
    hasil = {"format": "isyarat-rekaman", "huruf": [], "kata": [], "huruf_gerak": []}
    for tipe in ("huruf", "kata", "huruf_gerak"):
        folder = REKAMAN / tipe
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*/*.npy")):
            try:
                shape, data = baca_npy(f)
            except Exception as e:  # file rusak / format lain
                print(f"[lewati] {f}: {e}")
                continue
            n = 1 if tipe == "huruf" else shape[0]
            if len(data) != n * 126 * 4:
                print(f"[lewati] {f}: bentuk {shape} tidak cocok")
                continue
            item = {"label": f.parent.name.upper(), "n": n, "b64": base64.b64encode(data).decode()}
            if f.name.startswith("ext_"):  # sampel dari dataset publik, dibatasi terpisah saat melatih
                item["ext"] = True
            hasil[tipe].append(item)
    return hasil


def tulis_indeks_rekaman() -> dict:
    """Tulis indeks ke disk (hanya untuk --indeks-saja / hosting statis)."""
    d = buat_indeks_rekaman()
    try:
        INDEKS.parent.mkdir(parents=True, exist_ok=True)
        INDEKS.write_text(json.dumps(d), encoding="utf-8")
    except OSError as e:
        print(f"[peringatan] Tidak bisa menulis {INDEKS}: {e}")
    return d

TIPE = {
    ".js": "application/javascript", ".mjs": "application/javascript", ".wasm": "application/wasm",
    ".json": "application/json", ".webmanifest": "application/manifest+json", ".svg": "image/svg+xml",
    ".task": "application/octet-stream", ".txt": "text/plain; charset=utf-8", ".css": "text/css",
}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **TIPE}

    def do_GET(self):
        # Indeks rekaman dibuat langsung di memori (tidak menulis ke disk), selalu terbaru.
        if self.path.split("?")[0] == "/data/rekaman/rekaman_web.json":
            try:
                isi = json.dumps(buat_indeks_rekaman()).encode("utf-8")
            except Exception as e:
                print(f"[peringatan] indeks rekaman gagal dibuat: {e}")
                isi = b'{"format":"isyarat-rekaman","huruf":[],"kata":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(isi)))
            self.end_headers()
            self.wfile.write(isi)
            return None
        return super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if "404" in (fmt % args):
            sys.stderr.write("[404] " + (fmt % args) + "\n")


def ip_lan() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def buat_sertifikat(ip: str) -> tuple[Path, Path]:
    folder = SERT
    try:
        folder.mkdir(exist_ok=True)
    except OSError:
        import tempfile
        folder = Path(tempfile.gettempdir()) / "penerjemah-isyarat-sertifikat"
        folder.mkdir(exist_ok=True)
    crt, key = folder / "cert.pem", folder / "key.pem"
    if crt.exists() and key.exists():
        return crt, key
    try:
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-keyout", str(key), "-out", str(crt), "-subj", "/CN=penerjemah-isyarat",
                        "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost"],
                       check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        sys.exit(f"[error] Gagal membuat sertifikat ({e}). Pasang OpenSSL, atau jalankan tanpa --https "
                 "dan unggah folder ini ke hosting statis (lihat README_WEB.md).")
    return crt, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--https", action="store_true", help="aktifkan https agar bisa diakses dari HP")
    ap.add_argument("--tanpa-browser", action="store_true")
    ap.add_argument("--indeks-saja", action="store_true",
                    help="hanya buat data/rekaman/rekaman_web.json (untuk hosting statis), lalu keluar")
    args = ap.parse_args()
    if args.indeks_saja:
        tulis_indeks_rekaman()
        print(f"  Indeks ditulis ke {INDEKS}")
        return
    try:
        d = buat_indeks_rekaman()
    except Exception as e:
        print(f"[peringatan] gagal membaca data/rekaman: {e}")
        d = {"huruf": [], "kata": [], "huruf_gerak": []}
    ringkas = lambda t: ", ".join(f"{l}={n}" for l, n in sorted(
        {x["label"]: sum(1 for y in d[t] if y["label"] == x["label"]) for x in d[t]}.items())) or "-"
    print(f"  Rekaman di data/rekaman -> huruf: {ringkas('huruf')} | huruf_gerak: {ringkas('huruf_gerak')} | kata: {ringkas('kata')}")
    port = args.port or (8443 if args.https else 8000)
    ip = ip_lan()

    handler = functools.partial(Handler, directory=str(ROOT))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
    skema = "http"
    if args.https:
        crt, key = buat_sertifikat(ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(crt, key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        skema = "https"

    lokal = f"{skema}://localhost:{port}/"
    print("\n  Penerjemah Isyarat berjalan")
    print(f"  Komputer ini : {lokal}")
    if args.https:
        print(f"  HP / tablet  : {skema}://{ip}:{port}/   (Wi-Fi yang sama, terima peringatan sertifikat)")
    else:
        print(f"  HP / tablet  : jalankan ulang dengan --https, lalu buka https://{ip}:8443/")
    print("  Tekan Ctrl+C untuk berhenti.\n")
    if not args.tanpa_browser:
        webbrowser.open(lokal)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBerhenti.")


if __name__ == "__main__":
    main()
