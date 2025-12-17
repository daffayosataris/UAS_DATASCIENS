## INFORMASI PROYEK

**Judul Proyek:**  
[("Klasifikasi Rekomendasi Lensa Kontak Menggunakan Machine Learning dan Deep Learning")]

**Nama Mahasiswa:** Daffa Yosataris Taufiqul Hakim  
**NIM:** 233307041
**Program Studi:** Teknologi Informasi 
**Mata Kuliah:** Data Science 
**Dosen Pengampu:** Gus Nanang Syaifuddiin
**Tahun Akademik:** 2025/5(Ganjil)
**Link GitHub Repository:** https://github.com/daffayosataris/UAS_DATASCIENS.git  
**Link Video Pembahasan:** https://youtu.be/RepcIUE-7gA  

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. Memahami konteks masalah dan merumuskan problem statement secara jelas
2. Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. Melakukan data preparation yang sesuai dengan karakteristik dataset
4. Mengembangkan tiga model machine learning yang terdiri dari (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML
6. Melaporkan hasil eksperimen secara ilmiah dan sistematis
7. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
8. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW
### 2.1 Latar Belakang
Kesehatan mata merupakan salah satu aspek vital dalam kualitas hidup manusia. Seiring dengan meningkatnya kebutuhan akan koreksi penglihatan, penggunaan lensa kontak (contact lenses) menjadi alternatif populer selain kacamata, baik untuk alasan estetika maupun fungsional. Namun, penentuan jenis lensa kontak yang tepat bagi pasien bukanlah prosedur yang sederhana. Keputusan ini bergantung pada berbagai parameter medis yang kompleks, seperti usia pasien, jenis resep kacamata (spectacle prescription), ada tidaknya astigmatisme, dan tingkat produksi air mata (tear production rate).
Permasalahan utama dalam domain optometri adalah risiko kesalahan dalam merekomendasikan jenis lensa. Rekomendasi yang tidak tepat, misalnya memberikan lensa kontak pada pasien dengan produksi air mata rendah (reduced tear rate), dapat menyebabkan iritasi mata, infeksi, hingga kerusakan kornea permanen. Selain itu, proses pengambilan keputusan secara manual oleh praktisi terkadang memakan waktu dan rentan terhadap inkonsistensi, terutama ketika dihadapkan pada kombinasi atribut pasien yang beragam.
Oleh karena itu, penerapan teknologi kecerdasan buatan (Artificial Intelligence) khususnya Machine Learning menjadi solusi yang menjanjikan untuk membangun sistem pendukung keputusan klinis (Clinical Decision Support System). Dengan memanfaatkan data historis pasien, model klasifikasi dapat membantu optometris dalam menentukan rekomendasi lensa kontak yang paling aman dan efektif—apakah pasien sebaiknya menggunakan lensa kontak keras (hard), lunak (soft), atau tidak disarankan menggunakan lensa kontak sama sekali.
Proyek ini bertujuan untuk mengembangkan dan membandingkan performa tiga pendekatan Machine Learning, yaitu model berbasis aturan (Decision Tree), model ensemble (Random Forest), dan model Deep Learning (Multilayer Perceptron), menggunakan dataset standar Lenses dari UCI Machine Learning Repository. Dataset ini pertama kali diperkenalkan oleh Cendrowska (1987) untuk menguji algoritma logika rule-based. Melalui proyek ini, diharapkan dapat dihasilkan wawasan mengenai efektivitas algoritma pembelajaran mesin dalam menangani data medis berskala kecil namun memiliki aturan deterministik yang ketat.
Referensi:
1.	Cendrowska, J. (1987). PRISM: An algorithm for inducing modular rules. International Journal of  Man-Machine Studies, 27(4), 349-370. 
2.	Witten, I. H., & MacDonald, B. A. (1988). Using concept learning for knowledge acquisition. International Journal of Man-Machine Studies, 29(2), 171-196.




## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING
### 3.1 Problem Statements
Berdasarkan latar belakang di atas, rumusan masalah dalam proyek ini adalah:
1.	Bagaimana cara membangun model klasifikasi otomatis yang mampu merekomendasikan jenis lensa kontak (hard, soft, atau none) berdasarkan atribut medis pasien (usia, resep kacamata, astigmatisme, dan laju air mata)?
2.	Terdapat tantangan teknis terkait ukuran dataset yang sangat terbatas, yaitu hanya terdiri dari 24 instans, sehingga perlu diidentifikasi apakah model kompleks seperti Deep Learning efektif atau justru mengalami kesulitan (seperti overfitting/underfitting) dibandingkan model sederhana.
3.	Diperlukan analisis perbandingan untuk menentukan apakah dataset yang bersifat deterministik dan "disederhanakan"  ini lebih cocok diselesaikan menggunakan pendekatan berbasis aturan (rule-based) seperti Decision Tree atau pendekatan probabilistik seperti Neural Networks.
### 3.2 Goals
Berdasarkan rumusan masalah di atas, tujuan dari proyek ini adalah:
1.	Mengembangkan tiga model klasifikasi (Decision Tree sebagai baseline, Random Forest sebagai advanced, dan Multilayer Perceptron sebagai deep learning) untuk memprediksi rekomendasi lensa kontak.
2.	Mencapai akurasi prediksi yang optimal (target > 80% untuk model terbaik) dalam menentukan kelas target (Hard, Soft, atau None) berdasarkan fitur medis pasien.
3.	Mengevaluasi dan membandingkan performa ketiga model untuk membuktikan hipotesis bahwa algoritma sederhana (rule-based) bekerja lebih efektif dibandingkan Deep Learning pada dataset dengan jumlah sampel terbatas (24 data).
4.	Menghasilkan dokumentasi proyek dan kode yang terstruktur di GitHub agar eksperimen dapat dijalankan ulang (reproducible) oleh pihak lain.
### 3.3 Solution Approach
Untuk menyelesaikan permasalahan klasifikasi ini, proyek ini menerapkan tiga pendekatan model yang berbeda guna membandingkan efektivitas algoritma klasik dan modern pada dataset berskala kecil. Berikut adalah rincian model yang digunakan:
1.	Model 1 – Baseline Model: Decision Tree
Model ini dipilih sebagai pembanding dasar (baseline).
Algoritma: Decision Tree Classifier.
Alasan Pemilihan: Dataset Lenses pada dasarnya berisi aturan-aturan logika medis (contoh: Jika produksi air mata kurang, maka tidak boleh memakai lensa). Decision Tree bekerja dengan cara memecah data berdasarkan aturan "If-Then", sehingga secara teoritis sangat cocok untuk menangkap pola deterministik pada dataset ini tanpa memerlukan transformasi data yang rumit. Selain itu, model ini menghasilkan visualisasi pohon keputusan yang mudah diinterpretasikan (explainable AI).

2.	Model 2 – Advanced / ML Model: Random Forest
Model ini dipilih sebagai pengembangan dari model baseline.
Algoritma: Random Forest Classifier.
Alasan Pemilihan: Random Forest merupakan metode ensemble learning yang menggabungkan prediksi dari banyak Decision Tree (teknik Bagging). Tujuannya adalah untuk melihat apakah penggabungan banyak pohon keputusan dapat meningkatkan stabilitas prediksi dan mengurangi varians dibandingkan dengan satu pohon keputusan tunggal, terutama pada data dengan distribusi kategori yang tidak seimbang.
3.	Model 3 – Deep Learning Model (WAJIB): Multilayer Perceptron (MLP)
Model ini dipilih untuk memenuhi persyaratan penggunaan Deep Learning pada data tabular.
Arsitektur: Multilayer Perceptron (MLP) / Fully Connected Neural Network.
Konfigurasi:
1.	Input Layer: Disesuaikan dengan jumlah fitur setelah One-Hot Encoding.
2.	Hidden Layers: Menggunakan 2 hidden layers dengan fungsi aktivasi ReLU untuk menangkap pola non-linear.
3.	Output Layer: Menggunakan fungsi aktivasi Softmax dengan 3 neuron (sesuai jumlah kelas target: Hard, Soft, None).
Alasan Pemilihan: Meskipun Deep Learning biasanya membutuhkan data besar, eksperimen ini bertujuan untuk menguji batas kemampuan Neural Network sederhana dalam mempelajari pola pada dataset yang sangat terbatas (24 baris). Eksperimen ini akan menunjukkan apakah kompleksitas jaringan saraf tiruan mampu mengungguli atau justru kalah efisien dibandingkan algoritma klasik pada kasus small data
## 4. DATA UNDERSTANDING
### 4.1 Informasi Dataset
Sumber Dataset: UCI Machine Learning Repository (Lenses Data Set). Dataset ini aslinya didonasikan oleh Benoit Julien pada tahun 1990.
Deskripsi Dataset:
1.	Jumlah baris (rows): 24 
2.	Jumlah kolom (columns/features): 5 (4 Atribut Fitur + 1 Target Kelas) 
3.	Tipe data: Tabular (Categorical / Nominal) 
4.	Ukuran dataset: < 1 KB (408 bytes untuk file data) 
5.	Format file: .data (Text file)


### 4.2 Deskripsi Fitur
Dataset ini terdiri dari 4 atribut fitur nominal dan 1 atribut target (kelas). Berikut adalah rincian setiap atribut berdasarkan dokumentasi dataset:
Nama Fitur	Tipe Data	Deskripsi	Contoh Nilai (Encoding Asli)
age	Nominal	Usia pasien	1 (Young), 
2 (Pre-presbyopic), 
3 (Presbyopic)
spectacle_prescrip	Nominal	Jenis resep kacamata	1 (Myope), 
2 (Hypermetrope)
astigmatic	Nominal	Kondisi astigmatisme (silinder)	1 (No),
2 (Yes)
tear_production_rate	Nominal	Tingkat produksi air mata	1 (Reduced), 
2 (Normal)
class (Target)	Nominal	Rekomendasi lensa kontak	1 (Hard), 
2 (Soft), 
3 (None)

### 4.3 Kondisi Data
	Berdasarkan analisis awal terhadap dataset, berikut adalah rincian kondisi data:
1.	Missing Values: Tidak ada (0%). Dataset ini lengkap dan tidak memiliki nilai yang hilang (missing values) pada seluruh atributnya.
2.	Duplicate Data: Tidak ada. Setiap baris merepresentasikan kasus pasien yang unik dengan kombinasi atribut yang berbeda (dataset mencakup semua kemungkinan kombinasi atribut).
3.	Outliers: Tidak terdeteksi. Karena semua fitur bertipe kategorikal/nominal (bukan numerik kontinu), konsep outlier statistik standar tidak berlaku di sini. Semua nilai berada dalam rentang kategori yang didefinisikan (misal: 1, 2, atau 3).
4.	Imbalanced Data: Ya, dataset tidak seimbang (imbalanced).
1.	Kelas 1 (Hard Lens): 4 data
2.	Kelas 2 (Soft Lens): 5 data
3.	Kelas 3 (No Lens): 15 data
4.	Terlihat bahwa kelas "No Lens" mendominasi dataset.
5.	Noise: Tidak ada. Dokumentasi dataset menyatakan bahwa data ini "noise-free" (bebas noise).
6.	Data Quality Issues: Isu utama pada kualitas data bukanlah pada "kebersihan" data, melainkan pada ukuran data yang sangat kecil (hanya 24 baris). Hal ini menjadi tantangan besar, terutama bagi model Deep Learning yang membutuhkan banyak data untuk pelatihan agar tidak terjadi overfitting
### 4.3 Exploratory Data Analysis (EDA)
Berikut adalah hasil eksplorasi data menggunakan visualisasi untuk memahami 
1.	Visualisasi 1: Distribusi Kelas Target (Jenis Lensa)
 Insight: Visualisasi menunjukkan ketidakseimbangan kelas yang signifikan. Mayoritas pasien (15 orang) direkomendasikan untuk tidak menggunakan lensa kontak (No Lens). Jumlah pasien yang disarankan menggunakan Hard Lens dan Soft Lens jauh lebih sedikit (masing-masing 4 dan 5 orang). Ini mengindikasikan bahwa model mungkin akan cenderung memprediksi kelas mayoritas ("No Lens") jika tidak ditangani dengan baik.
2.	Visualisasi 2: Hubungan Produksi Air Mata (Tear Rate) dengan Jenis Lensa
 
Insight: Terdapat pola deterministik yang sangat kuat pada fitur ini.
1.	Jika produksi air mata kurang (Reduced/1), pasien secara mutlak masuk ke kategori No Lens.
2.	Pasien hanya direkomendasikan memakai lensa kontak (Hard atau Soft) jika produksi air mata mereka normal (Normal/2).
3.	Ini menunjukkan bahwa fitur tear_rate adalah fitur paling krusial dalam pengambilan keputusan.
3.	Visualisasi 3: Hubungan Umur dengan Jenis Lensa
 
Insight: Sebaran rekomendasi lensa terjadi di semua kelompok usia (Young, Pre-presbyopic, Presbyopic). Tidak ada satu kelompok usia yang secara eksklusif hanya memiliki satu jenis rekomendasi lensa. Artinya, usia sendiri tidak cukup untuk menentukan jenis lensa, namun harus dikombinasikan dengan fitur lain (seperti kondisi astigmatisme dan resep kacamata).
## 5. DATA PREPARATION
### 5.1 Data Cleaning
Karena dataset Lenses merupakan dataset standar yang telah dikurasi, proses pembersihan data yang dilakukan berfokus pada validasi integritas data dan penyesuaian struktur awal agar siap diproses. Berikut adalah rincian aktivitas yang dilakukan:
1.	Handling Missing Values:
a.	Kondisi: Berdasarkan pemeriksaan awal menggunakan fungsi .info() dan .isnull().sum(), tidak ditemukan adanya missing values (nilai yang hilang) pada dataset ini.
b.	Tindakan: Tidak diperlukan imputasi atau penghapusan baris. Seluruh 24 data instans lengkap dan valid.
2.	Removing Duplicates:
a.	Kondisi: Dataset ini merepresentasikan kombinasi unik dari atribut pasien. Berdasarkan pengecekan duplikasi, tidak ditemukan data ganda yang identik.
b.	Tindakan: Tidak ada penghapusan data. Semua data dipertahankan karena setiap baris mewakili kasus unik dari kombinasi atribut yang mungkin terjadi.
3.	Handling Outliers:
a.	Kondisi: Seluruh fitur dalam dataset (Usia, Resep Kacamata, Astigmatisme, Laju Air Mata) bertipe nominal/kategorikal yang disandikan dengan angka integer (1, 2, 3).
b.	Tindakan: Tidak dilakukan penghapusan outliers menggunakan metode statistik (seperti IQR atau Z-Score) karena konsep outliers numerik tidak relevan untuk data kategorikal nominal. Semua nilai yang ada valid sesuai dengan kamus data.
4.	Header Assignment (Penambahan Nama Kolom):
a.	Kondisi: File mentah lenses.data tidak memiliki baris header, sehingga saat dimuat, baris pertama data berpotensi dianggap sebagai nama kolom.
b.	Tindakan: Menambahkan nama kolom secara manual saat proses pemuatan data (loading) agar sesuai dengan dokumentasi dataset, yaitu: ['age', 'spectacle_prescrip', 'astigmatism', 'tear_rate', 'class'].
### 5.2 Feature Engineering
Mengingat karakteristik dataset yang berukuran kecil dan fitur-fiturnya yang bersifat nominal (kategorikal), proses feature engineering difokuskan pada pemilihan fitur yang relevan tanpa mengubah makna data aslinya.
1.	Feature Selection (Seleksi Fitur):
a.	Tindakan: Mempertahankan seluruh 4 fitur asli (age, spectacle_prescrip, astigmatism, tear_rate).
b.	Alasan: Berdasarkan Domain Knowledge (ilmu optometri) dan hasil EDA sebelumnya, keempat fitur ini merupakan parameter klinis vital dalam penentuan lensa kontak. Menghapus salah satu fitur berpotensi menghilangkan informasi krusial (misalnya: tear_rate sangat menentukan status "No Lens", sedangkan astigmatism menentukan jenis lensa khusus). Tidak dilakukan pengurangan dimensi (Dimensionality Reduction) karena jumlah fitur sudah sangat minimal.
2.	Feature Representation (Representasi Fitur):
a.	Tindakan: Memperlakukan semua fitur input sebagai data Nominal, bukan Ordinal atau Interval.
b.	Alasan: Meskipun data asli berupa angka (1, 2, 3), angka tersebut hanyalah kode representasi (contoh: 1 = Young, 2 = Pre-presbyopic). Tidak ada tingkatan matematis di mana "3 lebih besar dari 1". Oleh karena itu, fitur ini tidak digabungkan secara aritmatika (misal: rata-rata atau penjumlahan), melainkan akan ditransformasikan menjadi representasi biner pada tahap selanjutnya.
### 5.3 Data Transformation
Transformasi data dilakukan untuk mengubah data kategorikal menjadi format numerik yang dapat dipahami oleh algoritma Machine Learning, khususnya Deep Learning yang berbasis operasi matriks.
1.	Encoding Fitur (Input): One-Hot Encoding
a.	Metode: Menggunakan fungsi pd.get_dummies dari library Pandas.
b.	Implementasi: Mengubah setiap kolom fitur kategorikal (age, spectacle_prescrip, astigmatism, tear_rate) menjadi sekumpulan kolom biner (0 dan 1).
c.	Alasan:
1)	Data asli menggunakan representasi angka (1, 2, 3) namun bersifat Nominal.
2)	Jika dibiarkan dalam format integer asli, model Deep Learning akan salah menginterpretasikannya sebagai data ordinal (misalnya, menganggap nilai 3 lebih "tinggi" daripada 1).
3)	One-Hot Encoding mencegah bias urutan ini dengan memisahkan setiap kategori menjadi fitur independen. Contoh: Fitur age dengan 3 nilai dipecah menjadi 3 kolom: age_1, age_2, age_3.
2.	Encoding Target (Output): Label Adjustment
a.	Metode: Pengurangan nilai (Subtraction).
b.	Implementasi: Mengubah nilai kelas target asli dari {1, 2, 3} menjadi {0, 1, 2} dengan cara y = y - 1.
c.	Alasan:
1)	Library Deep Learning (TensorFlow/Keras) menggunakan indeks basis-0 (zero-based indexing) untuk fungsi loss sparse_categorical_crossentropy.
2)	Tanpa penyesuaian ini, model akan mengalami error saat menghitung probabilitas kelas karena mengharapkan indeks mulai dari 0 hingga N-1.
3.	Scaling:
a.	Tindakan: Tidak dilakukan proses Scaling (seperti MinMaxScaler atau StandardScaler).
b.	Alasan: Setelah proses One-Hot Encoding, seluruh fitur input sudah berada dalam skala yang seragam yaitu nilai biner 0 dan 1. Oleh karena itu, normalisasi tambahan tidak diperlukan.
### 5.4 Data Splitting
Mengingat ukuran dataset yang sangat terbatas (hanya 24 sampel) dan kondisi kelas yang tidak seimbang (imbalanced), strategi pembagian data dilakukan dengan sangat hati-hati untuk memastikan model dapat belajar dengan baik sekaligus dapat dievaluasi secara adil.
Strategi Pembagian:
1.	Training Set: 80% (19 sampel)
2.	Test Set: 20% (5 sampel)
Implementasi: Menggunakan fungsi train_test_split dari library Scikit-Learn dengan konfigurasi:
1.	test_size = 0.2
2.	random_state = 42
3.	stratify = y (Target)
Alasan Pemilihan Strategi:
1.	Keterbatasan Data (Small Dataset): Dengan total hanya 24 baris data, rasio 80:20 dipilih untuk memaksimalkan jumlah data yang digunakan untuk melatih model (19 data), namun tetap menyisakan porsi yang cukup (5 data) untuk pengujian akhir yang objektif.
2.	Distribusi Kelas Tidak Seimbang (Stratified Split): Ini adalah alasan terpenting. Karena jumlah sampel untuk kelas "Hard Lens" (4 data) dan "Soft Lens" (5 data) sangat sedikit, pengambilan acak biasa (random split) berisiko tinggi menyebabkan Test Set tidak memiliki perwakilan dari kelas minoritas tersebut (misalnya, Test Set hanya berisi kelas "No Lens" semua). Penggunaan parameter stratify=y memaksa pembagian data untuk mempertahankan proporsi asli dari setiap kelas pada data latih dan data uji, sehingga evaluasi model merepresentasikan performa pada semua kelas.
3.	Reproducibility: Penggunaan random_state=42 memastikan bahwa pembagian data ini konsisten setiap kali kode dijalankan, sehingga hasil eksperimen dapat direproduksi oleh pihak lain.
### 5.5 Data Balancing (jika diperlukan)
Teknik yang digunakan: Tidak dilakukan teknik Resampling (SMOTE atau Undersampling).
Penjelasan: Meskipun dataset teridentifikasi tidak seimbang (imbalanced) dengan dominasi kelas "No Lens" (15 data) dibandingkan "Hard Lens" (4 data) dan "Soft Lens" (5 data), keputusan untuk tidak melakukan Data Balancing diambil berdasarkan pertimbangan berikut:
1.	Ukuran Data Ekstrem Kecil (Extreme Small Data):
1.	Dataset hanya memiliki total 24 baris.
2.	Melakukan Undersampling pada kelas mayoritas akan menyisakan data latih yang terlalu sedikit untuk dipelajari oleh model.
3.	Melakukan Oversampling (SMOTE) pada kelas minoritas yang hanya berjumlah 4-5 sampel sangat berisiko menyebabkan overfitting. Model kemungkinan besar hanya akan menghafal pola data sintetis yang dibuat dari tetangga terdekat yang sangat sedikit jumlahnya, sehingga akurasi validasi menjadi bias.
2.	Strategi Alternatif:
1.	Sebagai ganti resampling, penanganan ketidakseimbangan dilakukan pada tahap Data Splitting (Bagian 5.4) menggunakan teknik Stratified Sampling. Hal ini menjamin bahwa meskipun jumlahnya sedikit, setiap kelas tetap terwakili secara proporsional baik dalam proses pelatihan maupun pengujian.
### 5.6 Ringkasan Data Preparation
Berikut adalah ringkasan seluruh tahapan persiapan data yang telah dilakukan sebelum masuk ke tahap pemodelan:
1.	Langkah 1: Penambahan Header Kolom
a.	Apa: Memberikan nama kolom (age, spectacle_prescrip, astigmatism, tear_rate, class) pada dataset mentah.
b.	Mengapa: File asli tidak memiliki header, sehingga data baris pertama akan dianggap salah sebagai nama kolom jika tidak diperbaiki.
c.	Bagaimana: Menggunakan parameter names saat memuat data dengan pd.read_csv.
2.	Langkah 2: Encoding Fitur Input (One-Hot Encoding)
a.	Apa: Mengubah fitur kategorikal nominal (1, 2, 3) menjadi vektor biner.
b.	Mengapa: Mencegah model Deep Learning salah menafsirkan data nominal sebagai data ordinal (urutan angka).
c.	Bagaimana: Menggunakan fungsi pd.get_dummies pada seluruh fitur input.
3.	Langkah 3: Penyesuaian Label Target
a.	Apa: Mengubah nilai kelas target dari {1, 2, 3} menjadi {0, 1, 2}.
b.	Mengapa: Library TensorFlow/Keras mengharuskan label klasifikasi dimulai dari indeks 0 untuk fungsi sparse categorical crossentropy.
c.	Bagaimana: Melakukan operasi pengurangan sederhana (y = y - 1).
4.	Langkah 4: Pembagian Data (Splitting)
a.	Apa: Membagi dataset menjadi 80% Data Latih dan 20% Data Uji.
b.	Mengapa: Untuk mengevaluasi performa model pada data yang belum pernah dilihat sebelumnya (data uji).
c.	Bagaimana: Menggunakan train_test_split dengan parameter stratify=y untuk menjaga keseimbangan proporsi kelas pada dataset yang kecil.
## 6. MODELING
### 6.1 Model 1 — Baseline Model
#### 6.1.1 Deskripsi Model
Nama Model: Decision Tree Classifier
Teori Singkat: Decision Tree adalah algoritma supervised learning non-parametrik yang digunakan untuk tugas klasifikasi dan regresi. Algoritma ini bekerja dengan cara memecah dataset menjadi himpunan bagian yang lebih kecil dan homogen secara berulang-ulang (recursive partitioning). Struktur model menyerupai pohon yang terdiri dari:
1.	Root Node: Fitur utama yang paling baik dalam memisahkan data.
2.	Internal Nodes: Titik keputusan berdasarkan nilai fitur tertentu.
3.	Leaf Nodes: Hasil akhir atau label kelas prediksi. Pemecahan data dilakukan menggunakan metrik seperti Gini Impurity atau Entropy (Information Gain) untuk menentukan fitur mana yang memberikan pemisahan kelas paling murni di setiap langkah.
Alasan Pemilihan: Decision Tree dipilih sebagai model baseline karena alasan berikut:
1.	Kesesuaian dengan Karakteristik Data: Dataset Lenses pada dasarnya berisi logika aturan medis (rule-based logic). Decision Tree bekerja secara alami dengan membuat aturan "Jika-Maka" (If-Then rules), sehingga sangat cocok untuk menangkap pola deterministik pada dataset ini.
2.	Interpretabilitas: Model ini termasuk kategori White-Box Model, yang artinya logika pengambilan keputusannya sangat transparan dan mudah dijelaskan kepada manusia (dalam hal ini, praktisi medis).
3.	Tidak Memerlukan Scaling: Algoritma ini tidak sensitif terhadap skala data, sehingga sangat efisien untuk data kategorikal yang telah di-encode.
#### 6.1.2 Hyperparameter
Parameter yang digunakan: Pada model baseline ini, konfigurasi parameter menggunakan pengaturan default dari library Scikit-Learn, dengan satu penyesuaian penting pada random state untuk reprodusibilitas.
- criterion: 'gini' (Default, untuk mengukur kualitas pemisahan) 
- splitter: 'best' (Default, memilih pemisahan terbaik di setiap node) 
- max_depth: None (Pohon tumbuh hingga semua daun murni) 
- random_state: 42 (Untuk memastikan hasil yang konsisten setiap kali kode dijalankan)
#### 6.1.3 Implementasi (Ringkas)
 
#### 6.1.4 Hasil Awal
Berdasarkan evaluasi awal menggunakan metrik Akurasi pada data uji (Test Set), model Decision Tree berhasil mencapai performa sempurna.
1.	Akurasi: 100% (1.0)
2.	Analisis Singkat: Model berhasil memprediksi seluruh data uji (5 sampel) dengan benar tanpa ada kesalahan klasifikasi. Hal ini mengindikasikan bahwa aturan keputusan yang dibangun oleh pohon keputusan sangat efektif dalam memetakan fitur input ke kelas target pada dataset ini.
### 6.2 Model 2 — ML / Advanced Model
#### 6.2.1 Deskripsi Model
	Nama Model: Random Forest Classifier
Teori Singkat: Random Forest adalah algoritma ensemble learning yang berbasis metode Bagging (Bootstrap Aggregating). Algoritma ini membangun banyak pohon keputusan (decision trees) pada saat pelatihan. Setiap pohon dilatih menggunakan subset acak dari data (bootstrap sample) dan subset acak dari fitur. Keputusan akhir (prediksi) diambil berdasarkan voting terbanyak (untuk klasifikasi) atau rata-rata (untuk regresi) dari seluruh pohon yang terbentuk. Pendekatan ini bertujuan untuk mengurangi varians dan risiko overfitting yang sering terjadi pada satu pohon keputusan tunggal.
Alasan Pemilihan: Random Forest dipilih untuk menguji apakah teknik ensemble mampu meningkatkan generalisasi pada dataset kecil ini. Dengan menggabungkan banyak pohon, diharapkan model dapat menangkap pola yang lebih stabil dan tidak bias terhadap noise tertentu, meskipun pada kasus dataset Lenses yang sangat deterministik, kompleksitas ini menjadi eksperimen yang menarik untuk dibandingkan dengan single tree.
Keunggulan:
1.	Lebih tahan terhadap overfitting dibandingkan Decision Tree tunggal.
2.	Stabil dan memiliki performa tinggi pada banyak jenis dataset.
3.	Dapat menangani data kategorikal dan imbalanced dengan baik.
Kelemahan:
1.	Kompleksitas komputasi lebih tinggi (membutuhkan waktu latih lebih lama dibanding DT).
2.	Kurang interpretable (sulit divisualisasikan secara sederhana) dibandingkan satu pohon keputusan, sehingga sering disebut sebagai Black Box Model.
#### 6.2.2 Hyperparameter
**Parameter yang digunakan:**
Parameter yang digunakan: Konfigurasi model menggunakan 100 pohon estimasi untuk memastikan stabilitas voting.
	- n_estimators: 100 
- random_state: 42 
- criterion: 'gini' 
**Hyperparameter Tuning (jika dilakukan):**
Tidak dilakukan Grid Search ekstensif karena ukuran dataset sangat kecil, sehingga parameter standar sudah cukup untuk mewakili performa algoritma ini.
#### 6.2.3 Implementasi (Ringkas)
 
#### 6.2.4 Hasil Model
Berdasarkan evaluasi pada data uji, Random Forest menunjukkan performa yang baik namun sedikit di bawah model baseline.
1.	Akurasi: 80% (0.8)
2.	Catatan Awal: Model berhasil memprediksi sebagian besar data dengan benar, namun terdapat kesalahan prediksi (misklasifikasi) pada satu sampel data uji. Hal ini kemungkinan disebabkan oleh teknik bootstrapping yang secara acak mungkin tidak menyertakan sampel krusial tertentu saat melatih beberapa pohon internalnya, mengingat jumlah data latih yang sangat terbatas (hanya 19 baris).


### 6.3 Model 3 — Deep Learning Model (WAJIB)
#### 6.3.1 Deskripsi Model
**Nama Model:** Multilayer Perceptron (MLP) / Feedforward Neural Network
** (Centang) Jenis Deep Learning: **
- [ V ] Multilayer Perceptron (MLP) - untuk tabular
- [    ] Convolutional Neural Network (CNN) - untuk image
- [    ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [    ] Transfer Learning - untuk image
- [    ] Transformer-based - untuk NLP
- [    ] Autoencoder - untuk unsupervised
- [    ] Neural Collaborative Filtering - untuk recommender
**Alasan Pemilihan:**  
Dataset Lenses merupakan data tabular terstruktur dengan fitur kategorikal. Arsitektur Multilayer Perceptron (MLP) adalah bentuk paling dasar dan efektif dari Deep Learning untuk menangani data non-gambar/non-sekuensial. Model ini dipilih untuk menguji apakah jaringan saraf tiruan mampu mempelajari pola non-linear dari atribut pasien untuk menentukan rekomendasi lensa, meskipun jumlah datanya sangat terbatas.
#### 6.3.2 Arsitektur Model
**Deskripsi Layer:**
Model dibangun menggunakan 4 Layer (1 Input Layer terintegrasi, 2 Hidden Layers, dan 1 Output Layer). Semua hidden layer menggunakan fungsi aktivasi ReLU untuk non-linearitas, sedangkan output layer menggunakan Softmax untuk klasifikasi multi-kelas.
No	Layer	Tipe Layer	Jumlah Neuron (Units)	Fungsi Aktivasi	Deskripsi & Fungsi

1	Input Layer	Dense	16	ReLU	Menerima 9 fitur input (one-hot encoding) dan memprosesnya ke dalam 16 neuron.
2	Hidden Layer 1	Dense	16	ReLU	Melakukan ekstraksi fitur yang lebih mendalam dari layer sebelumnya.
3	Hidden Layer 2	Dense	8	ReLU	Mengerucutkan (kompresi) informasi penting sebelum masuk ke tahap klasifikasi.
4	Output Layer	Dense	3	ReLU	Menghasilkan probabilitas output untuk 3 kelas target (Hard, Soft, None).

#### 6.3.3 Input & Preprocessing Khusus
Input shape: (9,) (Penjelasan: Input berjumlah 9 karena hasil One-Hot Encoding dari 4 fitur asli)
Preprocessing khusus untuk DL:
1.	One-Hot Encoding pada Fitur: Mengubah fitur kategori menjadi vektor biner agar bisa diproses sebagai input numerik oleh neuron.
2.	Label Encoding (Adjustment) pada Target: Mengubah nilai target kelas dari range 1-3 menjadi 0-2 agar kompatibel dengan loss function sparse_categorical_crossentropy di TensorFlow.
#### 6.3.4 Hyperparameter
**Training Configuration:**
- Framework: TensorFlow / Keras
 - Optimizer: Adam (Adaptive Moment Estimation) 
- Learning rate: Default (0.001) 
- Loss function: sparse_categorical_crossentropy (Cocok untuk target integer) 
- Metrics: accuracy 
- Batch size: 4 (Kecil, karena jumlah data sangat sedikit) 
- Epochs: 50 (Cukup untuk melihat konvergensi pada data kecil) 
- Validation data: Menggunakan X_test dan y_test
#### 6.3.5 Implementasi (Ringkas)
**Framework:** TensorFlow/Keras / PyTorch
 
#### 6.3.6 Training Process
Training Time: < 1 menit (Sangat cepat karena dataset kecil)
Computational Resource: Google Colab (CPU)
Training History Visualization:
(Silakan masukkan gambar grafik "Grafik Akurasi" dan "Grafik Loss" dari Google Colab di sini)
Analisis Training:
•	Overfitting/Underfitting: Mengingat jumlah data latih yang ekstrem kecil (19 sampel), grafik training cenderung fluktuatif (noisy). Model mungkin mengalami kesulitan untuk konvergen secara stabil (grafik naik turun tajam).
•	Konvergensi: Loss training menurun seiring bertambahnya epoch, namun akurasi validasi mungkin stagnan atau berubah drastis hanya karena satu prediksi yang salah/benar pada data test.
•	Epoch: 50 epoch sudah cukup. Menambah epoch lebih lanjut berisiko tinggi menyebabkan overfitting (menghafal data latih) tanpa meningkatkan performa pada data uji.
#### 6.3.7 Model Summary
Model: "sequential"
Layer Name	Layer Type	Output Shape	Param #
dense	Dense	(None, 16)	160
dense_1	Dense	(None, 16)	272
dense_2	Dense	(None, 8)	136
dense_3	Dense	(None, 3)	27
Total Params	-	-	595








## 7. EVALUATION
### 7.1 Metrik Evaluasi
Untuk mengevaluasi performa model klasifikasi pada proyek ini, metrik utama yang digunakan adalah Accuracy, didukung dengan visualisasi Confusion Matrix.
1. Accuracy (Akurasi)
1.	Definisi: Rasio jumlah prediksi yang benar (positif dan negatif) terhadap total keseluruhan data sampel.
a.	Rumus: 
 
2.	Alasan Pemilihan:
a.	Tujuan utama sistem rekomendasi medis ini adalah memberikan saran yang tepat kepada pasien. Akurasi memberikan gambaran langsung mengenai seberapa sering model memberikan rekomendasi yang benar dari total kasus yang diuji.
b.	Mengingat dataset ini memiliki ukuran yang sangat kecil (hanya 5 data uji), metrik akurasi menjadi indikator yang paling mudah diinterpretasikan untuk melihat performa model secara keseluruhan.
2. Confusion Matrix
1.	Definisi: Sebuah tabel yang memvisualisasikan performa model klasifikasi dengan membandingkan nilai aktual (Target) dengan nilai prediksi model.
2.	Alasan Pemilihan:
a.	Membantu mendeteksi kesalahan spesifik yang dilakukan model. Misalnya, apakah model cenderung salah memprediksi pasien yang seharusnya "Hard Lens" menjadi "No Lens". Hal ini penting untuk analisis kesalahan (error analysis) pada data medis.
### 7.2 Hasil Evaluasi Model
#### 7.2.1 Model 1 (Baseline)
Metrik:
- Accuracy: 1.0 (100%)




Confusion Matrix / Visualization: 
 
Analisis Singkat: Model Baseline mencapai skor sempurna. Ini menunjukkan bahwa aturan yang dihasilkan pohon keputusan mampu memisahkan kelas rekomendasi lensa dengan sangat tegas tanpa kesalahan pada data uji.
#### 7.2.2 Model 2 (Advanced/ML)
	Metrik:
- Accuracy: 0.8 (80%)
Confusion Matrix / Visualization: 
 
Analisis Singkat: Model Random Forest mengalami sedikit penurunan performa dibandingkan Baseline. Kesalahan prediksi terjadi pada 20% data uji (1 sampel salah dari 5 sampel). Hal ini kemungkinan disebabkan oleh proses pengacakan (randomness) pada saat pembentukan forest yang kurang optimal untuk dataset dengan jumlah sampel ekstrem kecil.
#### 7.2.3 Model 3 (Deep Learning)
Metrik:
- Accuracy: 0.6 (60%)




Confusion Matrix / Visualization: 
 
Analisis Singkat: Model Deep Learning menunjukkan performa terendah dibandingkan kedua model lainnya. Akurasi 60% menunjukkan bahwa model kesulitan mempelajari pola generalisasi dari hanya 19 data latih. Ini mengonfirmasi bahwa kompleksitas jaringan saraf tiruan kurang cocok untuk dataset yang sangat sederhana dan terbatas.
### 7.3 Perbandingan Ketiga Model
Berikut adalah ringkasan perbandingan performa ketiga model yang dikembangkan berdasarkan metrik Akurasi dan waktu pelatihan pada data uji (Test Set):
**Tabel Perbandingan:**
Model	Algoritma	Akurasi	Keterangan	Waktu Training (Estimasi)
Baseline (Model 1)	Decision Tree	100% (1.0)	Performa Terbaik	Sangat Cepat (< 1 detik)
Advanced (Model 2)	Random Forest	80% (0.8)	Baik	Cepat (~ 1 detik)
Deep Learning (Model 3)	MLP (Neural Network)	60% (0.6)	Cukup	Sedang (~ 5-10 detik)



**Visualisasi Perbandingan:**  
 
### 7.4 Analisis Hasil
Interpretasi:
1.	Model Terbaik: Model terbaik dalam eksperimen ini adalah Model 1 (Baseline: Decision Tree) yang mencapai akurasi sempurna 100%.
a.	Alasan: Dataset Lenses memiliki karakteristik rule-based (berbasis aturan logika) yang sangat deterministik dan bebas noise. Algoritma Decision Tree bekerja dengan memecah data berdasarkan aturan "Jika-Maka" (If-Then), yang secara natural sangat cocok dengan struktur data ini. Model mampu memetakan seluruh pola hubungan antara atribut medis dan rekomendasi lensa tanpa kesalahan.
2.	Perbandingan dengan Baseline: Berbeda dengan tren umum di mana model kompleks biasanya mengungguli model sederhana, pada proyek ini terjadi penurunan performa saat beralih ke model yang lebih canggih:
a.	Baseline (Decision Tree): 100% (Akurasi tertinggi).
b.	Advanced (Random Forest): Turun menjadi 80%. Teknik Bagging (pengambilan sampel acak) pada Random Forest kemungkinan menyebabkan hilangnya beberapa sampel data krusial dalam pembentukan pohon-pohon internalnya, mengingat jumlah data latih yang sangat sedikit (hanya 19 baris).
c.	Deep Learning (MLP): Turun signifikan menjadi 60%. Penurunan drastis ini mengonfirmasi bahwa kompleksitas jaringan saraf tidak efektif jika tidak didukung oleh jumlah data yang memadai.
3.	Trade-off:
a.	Performa vs Kompleksitas: Terdapat trade-off negatif. Meningkatkan kompleksitas model (dari DT ke MLP) justru menurunkan akurasi. Untuk kasus small data, model dengan kompleksitas rendah (DT) jauh lebih efisien.
b.	Waktu Training: Meskipun Deep Learning membutuhkan waktu komputasi paling lama dan sumber daya terbesar dibanding dua model lainnya, ia memberikan hasil terburuk. Ini menunjukkan inefisiensi penggunaan Deep Learning untuk dataset mikro.
4.	Error Analysis:
a.	Decision Tree: Tidak melakukan kesalahan prediksi pada data uji.
b.	Random Forest: Melakukan kesalahan pada 1 dari 5 data uji. Kemungkinan model gagal menangkap aturan spesifik untuk kelas minoritas (Hard/Soft Lens) karena variasi sampling.
c.	Deep Learning: Melakukan kesalahan pada 2 dari 5 data uji. Analisis menunjukkan model kesulitan membedakan batas keputusan (decision boundary) yang tegas antar kelas, dan cenderung bias ke arah kelas mayoritas atau gagal mengenali pola spesifik pada fitur astigmatism atau spectacle_prescrip.
5.	Overfitting/Underfitting:
a.	Deep Learning (Underfitting/Instability): Model Deep Learning mengalami kesulitan konvergensi yang stabil. Dengan hanya 19 sampel latih, model tidak memiliki cukup informasi untuk memperbarui bobot (weights) secara optimal, sehingga gagal menggeneralisasi pola pada data uji (Underfitting terhadap pola global).
b.	Decision Tree (Optimal Fitting): Model ini sangat pas (fit) dengan data karena sifat data yang deterministik. Pada dataset yang lebih besar dan noisy, hasil 100% mungkin mengindikasikan overfitting, namun pada dataset logika tertutup seperti ini, hasil tersebut valid sebagai representasi aturan yang benar.
## 8. CONCLUSION
### 8.1 Kesimpulan Utama
Model Terbaik: Model terbaik dalam proyek ini adalah Model 1 (Baseline: Decision Tree) yang berhasil mencapai tingkat akurasi tertinggi sebesar 100% (1.0) pada data uji.
Alasan: Keunggulan model Decision Tree disebabkan oleh karakteristik dataset Lenses yang bersifat deterministik dan berbasis aturan logika (rule-based). Struktur data ini sangat sesuai dengan cara kerja Decision Tree yang memecah keputusan berdasarkan aturan "Jika-Maka". Sebaliknya, model yang lebih kompleks seperti Random Forest dan Deep Learning justru mengalami penurunan performa karena jumlah data yang sangat terbatas (hanya 24 sampel) tidak cukup untuk melatih struktur kompleks tersebut secara optimal (data starvation), sehingga gagal melakukan generalisasi sebaik model sederhana.
Pencapaian Goals: Seluruh tujuan proyek yang ditetapkan pada Section 3.2 telah tercapai dengan rincian sebagai berikut:
1.	Pengembangan Model: Tiga model (Baseline, Advanced, Deep Learning) berhasil dibangun dan dilatih.
2.	Target Akurasi: Target akurasi > 80% berhasil dilampaui oleh Model Baseline (100%) dan dicapai oleh Model Advanced (80%).
3.	Analisis Perbandingan: Hipotesis bahwa "algoritma sederhana bekerja lebih efektif dibandingkan Deep Learning pada dataset sangat kecil" telah terbukti secara empiris melalui hasil eksperimen ini (DT 100% vs DL 60%).
4.	Reproducibility: Seluruh kode dan dokumentasi telah disusun secara sistematis di GitHub untuk menjamin keberulangan eksperimen.
### 8.2 Key Insights
Insight dari Data:
1.	Dominasi Fitur tear_production_rate: Analisis data menunjukkan pola deterministik yang sangat kuat: jika produksi air mata pasien "Kurang" (Reduced), maka secara otomatis rekomendasi adalah "Tidak Memakai Lensa" (No Lens). Fitur ini menjadi penentu utama ( root node ) dalam pengambilan keputusan. 
2.	Ketidakseimbangan Kelas Mencerminkan Realitas Medis: Mayoritas data (62.5%) masuk dalam kategori No Lens. Ini memberikan wawasan bahwa persyaratan medis untuk penggunaan lensa kontak cukup ketat, dan tidak semua pasien adalah kandidat yang cocok.
3.	Struktur Data Berbasis Aturan: Dataset ini terbukti "bersih" dari noise dan mengikuti logika medis yang konsisten. Hal ini menjelaskan mengapa model berbasis aturan (rule-based) sangat efektif dibandingkan model yang mengandalkan probabilitas statistik. 
Insight dari Modeling:
1.	Kompleksitas Bukan Jaminan: Eksperimen ini mematahkan asumsi bahwa model yang lebih canggih (Deep Learning) selalu lebih baik. Pada kasus extreme small data (24 baris), algoritma sederhana (Decision Tree) justru mengungguli algoritma kompleks karena kemampuannya membuat aturan tegas tanpa membutuhkan ribuan sampel data.
2.	Batas Kemampuan Deep Learning: Hasil akurasi 60% pada model MLP mengonfirmasi fenomena data starvation. Jaringan saraf tiruan membutuhkan volume data yang masif untuk belajar generalisasi pola. Tanpa data yang cukup, model DL cenderung tidak stabil dan gagal menangkap pola sederhana yang sebenarnya mudah dilihat oleh algoritma klasik.
### 8.3 Kontribusi Proyek
	Manfaat Praktis:
1.	Sistem Pendukung Keputusan Klinis (Clinical Decision Support System): Model Decision Tree yang dihasilkan dapat diimplementasikan sebagai alat bantu bagi optometris pemula atau mahasiswa kedokteran mata. Dengan memasukkan parameter pasien, sistem dapat memberikan rekomendasi awal secara instan, yang kemudian diverifikasi oleh ahli.
2.	Efisiensi dan Standardisasi: Penggunaan model ini dapat mengurangi variabilitas subjektif dalam pengambilan keputusan dan mempercepat proses penentuan resep lensa, terutama pada kasus-kasus standar di mana aturan medis (seperti tear rate) bersifat mutlak.
3.	Edukasi Pasien: Visualisasi pohon keputusan (decision tree visualization) dapat digunakan sebagai alat edukasi untuk menjelaskan kepada pasien secara logis mengapa mereka tidak disarankan menggunakan lensa kontak (misalnya karena faktor air mata atau astigmatisme).
Pembelajaran yang Didapat:
1.	Pemilihan Model yang Tepat (Model Selection): Saya mempelajari bahwa algoritma yang lebih kompleks dan populer seperti Deep Learning tidak selalu menjadi solusi terbaik. Untuk data berstruktur sederhana dan jumlah kecil, algoritma klasik seperti Decision Tree justru lebih powerful dan efisien.
2.	Pentingnya Data Preprocessing: Saya memahami betapa pentingnya teknik One-Hot Encoding dan Stratified Splitting untuk memastikan model Deep Learning dapat memproses data kategorikal dan dievaluasi secara adil pada dataset yang tidak seimbang (imbalanced).
3.	Analisis Kritis: Proyek ini melatih kemampuan analisis untuk tidak hanya melihat angka akurasi, tetapi memahami penyebab di baliknya—mengapa satu model gagal (data starvation) dan model lain berhasil (rule-based matching).
## 9. FUTURE WORK (Opsional)
Saran pengembangan untuk proyek selanjutnya:
Data:
1.	[x] Mengumpulkan lebih banyak data (Alasan: Ini adalah prioritas utama karena model Deep Learning (MLP) terbukti mengalami performa buruk (60%) akibat kurangnya data latih untuk generalisasi).
2.	[ ] Menambah variasi data
3.	[ ] Feature engineering lebih lanjut
Model:
1.	[ ] Mencoba arsitektur DL yang lebih kompleks
2.	[x] Hyperparameter tuning lebih ekstensif (Alasan: Untuk meningkatkan performa Random Forest yang masih di bawah Decision Tree, tuning parameter seperti max_depth atau min_samples_split mungkin membantu).
3.	[ ] Ensemble methods (combining models)
4.	[ ] Transfer learning dengan model yang lebih besar
Deployment:
1.	[ ] Membuat API (Flask/FastAPI)
2.	[x] Membuat web application (Streamlit/Gradio) (Alasan: Karena model Decision Tree sudah mencapai akurasi 100% dan sangat ringan, model ini sangat layak dideploy menjadi aplikasi web sederhana untuk digunakan oleh praktisi medis).
3.	[ ] Containerization dengan Docker
4.	[ ] Deploy ke cloud (Heroku, GCP, AWS)
Optimization:
1.	[ ] Model compression (pruning, quantization)
2.	[ ] Improving inference speed
3.	[ ] Reducing model size
## 10. REPRODUCIBILITY (WAJIB)
### 10.1 GitHub Repository
**Link Repository:** https://github.com/daffayosataris/UAS_DATASCIENS.git 
**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)
### 10.2 Environment & Dependencies
Python Version: Python 3.10 (Google Colab Environment)
**Main Libraries & Versions:**
1.	numpy
2.	pandas
3.	matplotlib
4.	seaborn
5.	scikit-learn
6.	tensorflow


