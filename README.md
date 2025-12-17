# 📘 Klasifikasi Rekomendasi Lensa Kontak Menggunakan Machine Learning dan Deep Learning
*Proyek Data Science - Klasifikasi Rekomendasi Lensa Kontak (Hard/Soft/None) berdasarkan atribut medisa di sini*

## 👤 Informasi
- **Nama:** Daffa Yosataris Taufiqul Hakim
- **Repo:** https://github.com/daffayosataris/UAS_DATASCIENS.git  
- **Video:** https://youtu.be/RepcIUE-7gA  

---

# 1. 🎯 Ringkasan Proyek
- Menyelesaikan permasalahan klasifikasi medis pada domain optometri .
- Melakukan data preparation (One-Hot Encoding & Stratified Splitting) untuk data kategorikal.
- Membangun 3 model: Baseline (Decision Tree), Advanced (Random Forest), Deep Learning (MLP).
- Melakukan evaluasi komparatif untuk membuktikan efektivitas model rule-based pada dataset kecil.

---

# 2. 📄 Problem & Goals
**Problem Statements:**  
- Bagaimana menentukan jenis lensa kontak yang tepat (Hard/Soft/None) berdasarkan parameter medis pasien yang kompleks?.
- Apakah model Deep Learning efektif diterapkan pada dataset yang sangat kecil (24 sampel) dibandingkan model sederhana?.

**Goals:**  
- Mengembangkan model klasifikasi dengan akurasi target >80%
- Membandingkan performa antara pendekatan Rule-Based (Decision Tree) dan Neural Networks pada kasus Extreme Small Data.

---
## 📁 Struktur Folder
```
project/
│
├── data/                   # Dataset
│   ├── lenses.data         # Data mentah
│   └── lenses.names        # Metadata
│
├── notebooks/              # Jupyter notebooks
│   └── UAS_Classification_Lenses.ipynb
│
├── src/                    # Source code tambahan (jika ada)
│
├── models/                 # Saved models (Opsional)
│   └── model_baseline.pkl
│
├── images/                 # Visualizations
│   ├── distribution.png
│   └── training_history.png
│
├── requirements.txt        # Dependencies
├── .gitignore
└── README.md
```
---

# 3. 📊 Dataset
- **Sumber:** UCI Machine Learning Repository (Lenses Data Set)
- **Jumlah Data:** 24 Baris (Instances).
- **Tipe:** Tabular (Kategorikal / Nominal).

### Fitur Utama
### Fitur Utama
| Fitur | Deskripsi | Tipe Data |
| :--- | :--- | :--- |
| `age` | Usia pasien (Young, Pre-presbyopic, Presbyopic) | Nominal |
| `spectacle_prescrip` | Jenis resep kacamata (Myope, Hypermetrope) | Nominal |
| `astigmatic` | Kondisi astigmatisme (No, Yes) | Nominal |
| `tear_production_rate` | Laju produksi air mata (Reduced, Normal) | Nominal |
| `class` | Target rekomendasi (Hard, Soft, None) | Nominal |

---

# 4. 🔧 Data Preparation
A. Cleaning: Memastikan tidak ada missing values (0%) dan duplikat.
B. Transformasi:
1. One-Hot Encoding untuk fitur input karena data bersifat nominal.
2. Label Adjustment pada target class (1-3 menjadi 0-2) agar kompatibel dengan TensorFlow.
C. Splitting: Pembagian 80% Train dan 20% Test menggunakan Stratified Split untuk menjaga proporsi kelas yang tidak seimbang.
---

# 5. 🤖 Modeling
- **Model 1 – Baseline:** Decision Tree Classifier (Criterion='gini', Random State=42).
- **Model 2 – Advanced ML:** Random Forest Classifier (n_estimators=100, Bagging).
- **Model 3 – Deep Learning:** Multilayer Perceptron (MLP) dengan 2 Hidden Layers + ReLU & Output Softmax.

---

# 6. 🧪 Evaluation
**Metrik:** Accuracy

### Hasil Singkat
### Hasil Singkat
| Model | Score (Akurasi) | Catatan |
| :--- | :---: | :--- |
| **Baseline (Decision Tree)** | **100%** | Performa Sempurna, mampu menangkap aturan logika medis dengan tepat. |
| **Advanced (Random Forest)** | 80% | Sedikit menurun karena variasi sampling pada data yang sangat sedikit. |
| **Deep Learning (MLP)** | 60% | Underfitting / Data Starvation karena jumlah data tidak cukup untuk generalisasi NN. |
,,
---

# 7. 🏁 Kesimpulan
- Model terbaik: Decision Tree (Baseline).
- Alasan: Dataset Lenses bersifat deterministik dan rule-based. Algoritma sederhana seperti Decision Tree bekerja lebih efisien dalam memetakan aturan "Jika-Maka" dibandingkan Deep Learning yang membutuhkan data masif.


- Insight penting: Fitur tear_production_rate adalah penentu utama; jika produksi air mata "Reduced", pasien otomatis tidak direkomendasikan memakai lensa kontak.
---

# 8. 🔮 Future Work
[x] Mengumpulkan lebih banyak data (Crucial untuk Deep Learning).
[x] Hyperparameter tuning lebih ekstensif pada Random Forest.
[x] Deployment menggunakan Streamlit untuk alat bantu medis sederhana

---

# 9. 🔁 Reproducibility
Untuk menjalankan proyek ini di lokal:
1. Clone Repository
git clone https://github.com/daffayosataris/UAS_DATASCIENS.git 
cd [NAMA_FOLDER]

2. Install Dependencies Gunakan environment Python 3.10+
pip install -r requirements.txt

3. Jalankan Notebook Buka file di folder notebooks/ menggunakan Jupyter Notebook atau VS Code.
