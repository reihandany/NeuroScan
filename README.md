# Klasifikasi Tumor Otak MRI

Notebook proyek ini membandingkan performa dua arsitektur deep learning, yaitu MobileNetV2 dan EfficientNetB0, untuk mengklasifikasikan citra MRI otak ke empat kelas:

- Glioma
- Meningioma
- Tidak ada tumor (`no_tumor`)
- Pituitary

Proyek menggunakan TensorFlow/Keras dan disiapkan untuk dijalankan secara lokal pada Windows melalui Jupyter Notebook atau VS Code.

## Hasil Eksperimen

Empat skenario dilatih menggunakan gambar berukuran 224 x 224 piksel:

| Skenario | Accuracy | Precision Macro | Recall Macro | F1 Macro | AUC Macro OvR |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 tanpa augmentasi | 0.9554 | 0.9551 | 0.9546 | 0.9548 | 0.9955 |
| MobileNetV2 dengan augmentasi | 0.9128 | 0.9140 | 0.9108 | 0.9103 | 0.9923 |
| EfficientNetB0 tanpa augmentasi | 0.9356 | 0.9351 | 0.9344 | 0.9347 | 0.9916 |
| EfficientNetB0 dengan augmentasi | 0.8920 | 0.8955 | 0.8897 | 0.8890 | 0.9871 |

MobileNetV2 tanpa augmentasi memberikan performa terbaik pada data uji berdasarkan accuracy, macro F1, dan macro AUC.

## Struktur Dataset

Dataset lokal berada di folder `Brain Tumor MRI`:

```text
Brain Tumor MRI/
├── glioma/
├── meningioma/
├── notumor/
└── pituitary/
```

Folder dataset berisi 7.023 file gambar. Setelah pemeriksaan dan deduplikasi citra identik, notebook menggunakan 6.726 citra unik (297 duplikat tambahan dikecualikan) untuk pembagian data:

| Pembagian | Jumlah |
|---|---:|
| Train | 4.708 |
| Validation | 1.009 |
| Test | 1.009 |

Pembagian menggunakan rasio 70%/15%/15% dengan seed acak `42`.

## Struktur Proyek

```text
MRI/
├── Brain Tumor MRI/
├── dataset_splits/
│   ├── train_split.csv
│   ├── val_split.csv
│   └── test_split.csv
├── saved_models/
│   ├── Skenario1_MobileNetV2_NoAug_best.keras
│   ├── Skenario2_MobileNetV2_Aug_best.keras
│   ├── Skenario3_EfficientNetB0_NoAug_best.keras
│   └── Skenario4_EfficientNetB0_Aug_best.keras
├── results/
│   ├── test_summary.csv
│   └── *_report.txt
├── app.py
├── class_names.json
├── requirements.txt
├── brain_tumor_mri_classification.ipynb
└── README.md
```

## Persyaratan

- Windows
- Python 3.10–3.12 untuk dependency dashboard yang dipatok di `requirements.txt`
- Paket dashboard dipasang dengan `requirements.txt`
- Notebook juga menggunakan Matplotlib, Seaborn, dan Jupyter

Contoh instalasi paket:

```powershell
python -m pip install -r requirements.txt
```

Untuk menjalankan notebook, pasang dependency tambahannya jika belum tersedia:

```powershell
python -m pip install matplotlib seaborn jupyter
```

## Menjalankan Dashboard

Dashboard Streamlit menggunakan model MobileNetV2 tanpa augmentasi untuk prediksi
gambar MRI. Urutan label keluaran model ditentukan oleh `class_names.json`:
indeks 0–3 masing-masing adalah `glioma`, `meningioma`, `no_tumor`, dan
`pituitary`. Dashboard juga menampilkan ringkasan evaluasi CSV dan empat laporan
klasifikasi di folder `results/`.

Jalankan dari folder proyek:

```powershell
streamlit run app.py
```

Pastikan model `saved_models/Skenario1_MobileNetV2_NoAug_best.keras`,
`class_names.json`, dan file hasil evaluasi tersedia. File model harus ikut
disertakan atau diunduh pada proses deployment. Hasil dashboard hanya untuk
tujuan pembelajaran dan bukan diagnosis medis.

## Menjalankan Notebook

1. Buka folder proyek sebagai workspace di VS Code atau terminal.
2. Pastikan struktur folder `Brain Tumor MRI/glioma`, `meningioma`, `notumor`, dan `pituitary` tersedia.
3. Pilih kernel Python yang memiliki paket TensorFlow.
4. Buka `brain_tumor_mri_classification.ipynb`.
5. Jalankan semua cell dari atas ke bawah.

Notebook secara otomatis menentukan direktori proyek dengan `Path.cwd()` dan mencari dataset pada folder `Brain Tumor MRI`. Notebook tidak lagi memerlukan Google Colab atau Google Drive.

## Alur Notebook

1. Mengecek dataset lokal.
2. Melakukan exploratory data analysis.
3. Menelusuri citra rusak atau tidak valid.
4. Membagi dataset menjadi train, validation, dan test.
5. Menyimpan daftar pembagian ke `dataset_splits/`.
6. Melakukan preprocessing dan augmentasi citra.
7. Melatih MobileNetV2 dan EfficientNetB0.
8. Menyimpan model terbaik pada `saved_models/`.
9. Mengevaluasi akurasi, precision, recall, F1, dan AUC.
10. Menampilkan confusion matrix untuk setiap skenario.

## Output

Setelah seluruh notebook dijalankan, hasil file akan disimpan di:

- `dataset_splits/`: file CSV pembagian data
- `saved_models/`: model terbaik untuk masing-masing skenario
- `hasil_evaluasi_4_skenario.csv`: ringkasan metrik evaluasi

## Catatan

- Gunakan GPU lokal atau Colab secara opsional untuk mempercepat pelatihan.
- Nilai hasil dapat sedikit berbeda bergantung versi TensorFlow, CUDA, dan perangkat keras.
- Model ini dibuat untuk pembelajaran dan eksperimen; bukan untuk diagnosis medis tanpa validasi klinis.
