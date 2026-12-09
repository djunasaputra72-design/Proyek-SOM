# Penerapan Self-Organizing Map untuk Pengelompokan Data Prestasi Mahasiswa

## Deskripsi
Proyek ini menerapkan metode Self-Organizing Map (SOM) untuk memetakan dan mengelompokkan data prestasi mahasiswa berdasarkan beberapa indikator akademik.

Dataset yang digunakan merupakan data simulasi untuk keperluan pembelajaran.

## Tujuan
Menerapkan algoritma Self-Organizing Map untuk melihat pola pengelompokan mahasiswa berdasarkan indikator prestasi akademik.

## Data yang Digunakan
Data memiliki empat fitur:
- IPK
- Kehadiran
- Nilai tugas
- Nilai ujian

## Teknologi
- Python 3.12
- NumPy
- Pandas
- Matplotlib
- MiniSom
- Scikit-learn

## Tahapan
1. Menyiapkan dataset prestasi mahasiswa.
2. Melakukan normalisasi data.
3. Membuat model Self-Organizing Map.
4. Melatih model menggunakan data.
5. Menentukan posisi setiap mahasiswa pada peta SOM.
6. Menampilkan visualisasi hasil pengelompokan.

## Cara Menjalankan
Install library yang dibutuhkan:

```bash
pip install numpy pandas matplotlib minisom scikit-learn
```

Jalankan program:

```bash
python som.py
```

## Hasil
Program menampilkan hasil pemetaan mahasiswa berdasarkan neuron SOM dan menghasilkan grafik visualisasi bernama `hasil_som.png`.

## Catatan
Dataset pada proyek ini merupakan data simulasi, bukan data akademik mahasiswa sebenarnya.