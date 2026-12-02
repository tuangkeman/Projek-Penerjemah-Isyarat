"""
Konfigurasi utama proyek Penerjemah Isyarat.
Semua path dan parameter penting dikumpulkan di sini agar mudah diubah.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
KB_DIR = ROOT / "kb"
REKAMAN_DIR = DATA_DIR / "rekaman"

FILE_ALFABET_NPZ = DATA_DIR / "alfabet_landmarks.npz"
FILE_KATA_NPZ = DATA_DIR / "kata_landmarks.npz"
FILE_MODEL_ALFABET = MODEL_DIR / "model_alfabet.joblib"
FILE_MODEL_KATA = MODEL_DIR / "model_kata.joblib"
FILE_MODEL_YOLO = MODEL_DIR / "yolo_bisindo.pt"

FILE_KB_ISYARAT = KB_DIR / "isyarat.json"
FILE_KB_ATURAN = KB_DIR / "aturan.json"
FILE_KB_KALIMAT = KB_DIR / "aturan_kalimat.json"
FILE_KB_LEKSIKON = KB_DIR / "leksikon.txt"

FILE_HAND_TASK = MODEL_DIR / "hand_landmarker.task"
URL_HAND_TASK = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

N_TANGAN = 2
N_TITIK = 21
PANJANG_SEKUENS = 16
MIN_FRAME_BERTANGAN = 6

WL_BISINDO_LABEL = [
    "AIR", "BELAJAR", "CARI", "HARI", "INGAT", "LAGI", "MAAF", "MAKAN",
    "MOTOR", "SAYA", "TERIMA_KASIH", "TULI", "APA", "SIAPA", "KAPAN",
    "DI_MANA", "MENGAPA", "BAGAIMANA", "MERAH", "KUNING", "HIJAU", "HITAM",
    "DENGAR", "BERANGKAT", "DATANG", "TEMAN", "KELUARGA", "RUMAH", "PAGI",
    "SIANG", "SORE", "MALAM",
]

JENDELA_KATA_DETIK = 2.0
MIN_DURASI_KATA_DETIK = 0.8
PREDIKSI_KATA_TIAP = 3
