# Klasifikasi Investasi dengan Naïve Bayes

Aplikasi Streamlit untuk mengklasifikasikan keputusan investasi nasabah menggunakan
algoritma Naïve Bayes. Aplikasi menampilkan dataset, rekap probabilitas,
hasil klasifikasi, dan evaluasi model.

## Demo

Coba aplikasi yang sudah dipublikasikan di Streamlit Community Cloud:
[Naïve Bayes Investment Classifier](https://naive-bayes-investment-classifier-fdlctb7jqdapggccxuuydb.streamlit.app/).

## Fitur

- Menampilkan data training dan distribusi kelas.
- Menghitung prior kelas dan probabilitas kondisional setiap fitur.
- Mengklasifikasikan keputusan investasi dari atribut nasabah yang dipilih.
- Menampilkan probabilitas hasil klasifikasi yang telah dinormalisasi serta detail
  perhitungannya.
- Menampilkan akurasi dan confusion matrix berdasarkan data training.

## Dataset

Aplikasi membaca `dataset_training_investasi.csv` dari folder project dengan
pemisah titik koma (`;`). CSV harus memiliki kolom berikut:

| Kolom | Keterangan |
| --- | --- |
| `Umur` | Kategori umur nasabah |
| `Status` | Status nasabah |
| `Penghasilan` | Kategori penghasilan |
| `Hutang Konsumtif` | Status hutang konsumtif |
| `Investasi` | Kelas keputusan investasi (`Ya` atau `Tidak`) |

Kolom `Investasi` harus menjadi kolom terakhir karena digunakan sebagai target.
Nama kolom empat atribut harus sesuai persis dengan tabel di atas.

## Persyaratan

- Python 3.9 atau lebih baru
- Dependensi yang tercantum di `requirements.txt`

## Menjalankan aplikasi

Jalankan perintah berikut dari folder project:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit akan menampilkan alamat lokal aplikasi di terminal. Buka alamat
tersebut di browser.

## Catatan perhitungan

Probabilitas kondisional dihitung tanpa Laplace smoothing. Jika suatu
likelihood bernilai nol, klasifikasi menggunakan nilai kecil untuk menghindari
`log(0)`. Evaluasi akurasi dan confusion matrix dihitung pada dataset training
yang sama, bukan pada data uji terpisah.
