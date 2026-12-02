# Projek-Penerjemah-Isyarat
Projek Akhir Mata Kuliah Kecerdasan Artifisial. Kami membuat aplikasi penerjemah isyarat berbasis bisindo yang dijalankan di laptop/pc pengguna.

## 1. Menjalankan

Browser hanya mengizinkan kamera di `https://` atau `http://localhost`, jadi jangan klik ganda `index.html`.

| Perangkat | Cara |
|---|---|
| Windows | klik ganda **`JALANKAN.bat`** (perlu Python 3), browser terbuka di `http://localhost:8000` |
| macOS / Linux | `./jalankan.sh` atau `python3 jalankan_web.py` |
| HP / tablet (Wi-Fi sama dengan laptop) | di laptop: `python jalankan_web.py --https`, lalu buka alamat `https://192.168.x.x:8443` yang tercetak di HP, pilih *Lanjutkan* pada peringatan sertifikat |
| Di mana saja (paling mudah untuk HP) | unggah seluruh folder ini ke hosting statis gratis berbasis https: GitHub Pages, Netlify (seret folder ke app.netlify.com/drop), Vercel, atau Cloudflare Pages |

Setelah dibuka sekali, aplikasi bisa di-*install* (menu browser → "Install app" / "Tambahkan ke layar utama")
dan tetap berjalan offline.

## 2. Model: dari mana?

Aplikasi butuh model alfabet dan/atau kata. Ada tiga sumber (pilih di ⚙ Pengaturan → Model):

1. **Dari dataset Python yang sudah ada** (disarankan, akurasi terbaik)
   ```bash
   python scripts/siapkan_alfabet.py --src dataset/...      # seperti biasa, menghasilkan data/alfabet_landmarks.npz
   python scripts/ekspor_web.py --tipe alfabet               # -> models/model_alfabet.web.json
   python scripts/siapkan_kata.py --src dataset/wl-bisindo
   python scripts/ekspor_web.py --tipe kata                  # -> models/model_kata.web.json
   ```
   Model yang sudah dilatih `latih_model.py` juga bisa diekspor langsung bila algoritmanya MLP/KNN:
   `python scripts/ekspor_web.py --tipe alfabet --dari-joblib`.
2. **Rekam langsung di browser**: tab *Rekam data* → pilih label → *Mulai merekam* → *Latih model*.
   Data tersimpan di browser itu, dan bisa diunduh sebagai zip berstruktur `data/rekaman/<tipe>/<LABEL>/*.npy`
   (format sama persis dengan `scripts/rekam_data.py`, jadi bisa ikut dilatih ulang di Python).
3. **Muat file** `.web.json` lewat Pengaturan (mis. model yang diunduh dari perangkat lain).

### Menambahkan rekaman ke dataset (langkah di Windows / VS Code)

1. Di tab *Rekam data*, rekam **minimal 2 label berbeda** (mis. `AKU` dan `MAKAN`), masing-masing ±20 sampel.
   Model selalu membandingkan antar-label, jadi 1 label saja tidak bisa dilatih.
2. Klik **Unduh dataset (.zip)**. Ekstrak zip itu **langsung di folder proyek** (folder yang berisi `index.html`),
   sehingga file masuk ke `data/rekaman/kata/AKU/*.npy` dan seterusnya. Yang ditambahkan adalah file `.npy` dari zip,
   bukan file `.json`.
3. Tutup lalu jalankan lagi `JALANKAN.bat` (atau di terminal VS Code: `python jalankan_web.py`).
   Terminal akan menampilkan `Rekaman di data/rekaman -> kata: AKU=20, MAKAN=20`, dan aplikasi web
   otomatis melatih model dari folder itu saat dibuka (refresh halaman bila sudah terbuka).
4. Opsional, untuk model yang lebih akurat (perlu `pip install scikit-learn numpy`):
   `python scripts/ekspor_web.py --tipe kata` → membuat `models/model_kata.web.json` dari `data/rekaman`
   (dan `data/kata_landmarks.npz` bila ada).
5. Di tab *Terjemah*, pilih mode **Kata** untuk label kata, atau **Alfabet** untuk huruf.

Catatan:
- Rekaman di browser tersimpan per alamat. `localhost:8000` dan `192.168.x.x:8443` dianggap browser yang berbeda,
  jadi unduh zip-nya dan simpan di `data/rekaman` agar bisa dipakai di semua perangkat.
- Label yang belum ada di `kb/isyarat.json` (mis. `AKU`) tetap dikenali dan masuk ke kalimat. Tambahkan ke
  `kb/isyarat.json` bila ingin mengatur kelas kata, kategori, atau saran respon.
- Untuk hosting statis (Netlify/GitHub Pages), jalankan dulu `python jalankan_web.py --indeks-saja` agar
  `data/rekaman/rekaman_web.json` ikut terunggah.

## 3. Ringan tapi tetap tajam

- Kamera direkam pada resolusi tinggi (otomatis 480p/720p/1080p sesuai perangkat, bisa diubah di Pengaturan)
  dan ditampilkan penuh dengan kerangka tangan digambar sesuai kepadatan layar (retina).
- Deteksi tangan memakai GPU bila ada; aplikasi **mengukur sendiri** dan pindah ke CPU bila ternyata lebih cepat.
- Mode hemat daya membatasi deteksi ±30 kali/detik dan memberi jeda otomatis pada perangkat lambat,
  serta berhenti saat tab tidak terlihat atau berpindah ke halaman lain.
- Model menerima titik tangan yang sudah dinormalisasi, jadi hasilnya tidak bergantung pada resolusi kamera.

## 4. Kesetaraan dengan versi Python

`web/js/fitur.js`, `inferensi.js`, dan `penerjemah.js` adalah port baris-per-baris dari `core/features.py`,
`core/inference.py`, dan `core/translator.py`. Sudah diuji: fitur frame/sekuens selisih < 1e-6, probabilitas
MLP/KNN identik dengan scikit-learn, dan simulator inferensi menghasilkan kalimat & jejak aturan yang sama.

## 5. Catatan

- Folder `kb/` tidak ada di zip asli, jadi isinya (isyarat, aturan, aturan kalimat, leksikon) disusun ulang
  agar kompatibel dengan mesin inferensi. Silakan ganti dengan versi kalian sendiri bila punya.
- `web/vendor/mediapipe` dan `models/hand_landmarker.task` disertakan agar bisa offline. Bila dihapus,
  aplikasi otomatis mengambilnya dari CDN.
- `app.py` (Streamlit) tetap ada dan masih bisa dipakai seperti sebelumnya.
