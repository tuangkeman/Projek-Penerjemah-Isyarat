# Folder models/

- `hand_landmarker.task`      model MediaPipe pendeteksi tangan (dipakai versi Python & web)
- `model_alfabet.joblib`, `model_kata.joblib`   hasil `scripts/latih_model.py` (versi Python/Streamlit)
- `model_alfabet.web.json`, `model_kata.web.json`  model untuk aplikasi web, dibuat dengan
  `python scripts/ekspor_web.py --tipe alfabet|kata` atau tombol "Unduh model (.json)" di tab Rekam data.
  Aplikasi web memuat file ini otomatis.
