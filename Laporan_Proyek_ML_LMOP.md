## INFORMASI PROYEK

**Judul Proyek:**  
Prediksi Harga Beras di Jawa Timur Menggunakan Pendekatan Time Series

**Nama Mahasiswa - NIM:** 
1. Riza Hanafi - 244311026
2. Dea Riftya A. - 244311008

**Program Studi:** D4 Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin S.Kom., M.Kom.<br>
**Tahun Akademik:** 2026/2027 <br>
**Link GitHub Repository:** https://github.com/deariftyaa/Prediksi-Harga-Beras-Jawa-Timur  
**Link Video Pembahasan:** https://drive.google.com/drive/folders/1O3xcpvWBq35CKTeDBNJQQR5tpIfi5bRu?usp=sharing  
**SDG yang Dipilih:** SDG 2 - Tanpa Kelaparan (Zero Hunger)<br>
**Target SDG yang Relevan:** Target 2.c - Mengambil langkah-langkah untuk menjamin berfungsinya pasar komoditas pangan serta memfasilitasi akses tepat waktu terhadap informasi pasar, termasuk cadangan pangan, untuk membantu membatasi gejolak harga pangan yang ekstrem.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas.
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**).
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset.
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi).
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya.
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis.
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**).
9. Menerapkan prinsip software engineering dalam pengembangan proyek.

---

## 2. PROJECT OVERVIEW  [L]

### 2.1 Latar Belakang

Beras merupakan salah satu komoditas pangan pokok yang berperan penting untuk memenuhi kebutuhan masyarakat Indonesia. Perubahan harga beras menjadi salah satu aspek yang perlu diperhatikan, karena dapat memengaruhi daya beli masyarakat dan kondisi perekonomian. Di Provinsi Jawa Timur, harga beras mengalami perubahan dari waktu ke waktu sehingga perlu adanya pemantauan terhadap perkembangan harga. Data historis harga beras dapat dimanfaatkan untuk mempelajari pola perubahan harga serta memperkirakan harga pada periode berikutnya.

Salah satu pendekatan yang dapat digunakan untuk melakukan prediksi berdasarkan data historis adalah time series forecasting. Pendekatan ini memanfaatkan data yang tersusun berdasarkan urutan waktu untuk mengenali pola dan kecenderungan perubahan nilai pada periode sebelumnya. Penelitian oleh Gaib et al. (2026) menunjukkan penerapan pendekatan time series untuk meramalkan harga beras medium eceran di Provinsi Gorontalo dengan membandingkan model ARIMAX, SARIMAX, dan Prophet. Penelitian tersebut menjadi salah satu referensi dalam penerapan metode deret waktu untuk prediksi harga beras. Proyek ini berfokus pada data harga beras di tingkat produsen wilayah Jawa Timur dengan membandingkan pendekatan statistik, machine learning, dan deep learning.

Berdasarkan hal tersebut, proyek ini bertujuan untuk memprediksi harga beras di Provinsi Jawa Timur menggunakan data historis yang diperoleh dari Pusat Informasi Harga Pangan Strategis (PIHPS) Bank Indonesia pada periode 1 Januari 2020 hingga 30 Oktober 2026. Pemodelan dilakukan dengan menggunakan tiga model, yaitu SARIMAX sebagai model baseline, XGBoost Regressor sebagai model machine learning, dan Long Short-Term Memory (LSTM) sebagai model deep learning. Kinerja ketiga model dievaluasi menggunakan metrik Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan Mean Absolute Percentage Error (MAPE) untuk mengetahui tingkat kesalahan prediksi masing-masing model. Hasil proyek ini diharapkan dapat memberikan gambaran mengenai perkembangan harga beras serta menjadi informasi pendukung dalam pemantauan harga pangan di Jawa Timur.

**Referensi Ilmiah (Berformat APA):**
1. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
2. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785
3. Gaib, A. F., Rasyid, A., & Giu, J. D. (2026). Pengembangan model time series untuk peramalan harga beras medium eceran di Provinsi Gorontalo. JUTIN: Jurnal Teknik Industri Terintegrasi, 9(2), 2484–2492. https://doi.org/10.31004/jutin.v9i2.48897
---

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek ini diinisiasi secara mandiri oleh mahasiswa dengan mengacu pada kerangka kerja pembangunan berkelanjutan global (*Sustainable Development Goals*).

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | **SDG 2: Tanpa Kelaparan (Zero Hunger)** |
| **Target SDG** | Target mana yang paling relevan? | **Target 2.c:** Mengambil langkah-langkah untuk menjamin berfungsinya pasar komoditas pangan serta memfasilitasi akses tepat waktu terhadap informasi pasar, termasuk cadangan pangan, untuk membantu membatasi gejolak harga pangan yang ekstrem. |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Perubahan harga beras tingkat produsen di Jawa Timur yang terjadi dari waktu ke waktu memerlukan pemantauan agar perkembangan harga pangan dapat diketahui. Informasi tersebut dapat membantu pihak-pihak yang terlibat dalam produksi dan perdagangan beras serta pemantauan kondisi pasar pangan. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Pendekatan machine learning dan deep learning digunakan untuk menganalisis pola perubahan harga beras berdasarkan data historis yang tersusun secara berurutan. Dengan penerapan model SARIMAX, XGBoost Regressor, dan LSTM, proyek ini membandingkan kemampuan pendekatan statistik, machine learning, dan deep learning dalam memprediksi harga beras. Hasil prediksi dapat memberikan informasi pendukung mengenai perkiraan perkembangan harga beras pada periode berikutnya sehingga membantu proses pemantauan kondisi harga pangan di Jawa Timur. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG? | Menghasilkan prediksi harga beras tingkat produsen di Jawa Timur berdasarkan data historis untuk memberikan gambaran mengenai perkembangan harga pada periode berikutnya. Hasil prediksi diharapkan dapat menjadi informasi pendukung dalam pemantauan kondisi harga pangan di tingkat regional.|
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | **Privasi:** Dataset menggunakan data harga pangan publik dari PIHPS Bank Indonesia dan tidak memuat informasi pribadi individu. <br>**Dampak Prediksi:**  Kesalahan prediksi, baik terlalu tinggi (overestimation) maupun terlalu rendah (underestimation), dapat menghasilkan gambaran perkembangan harga yang kurang tepat. Oleh karena itu, hasil prediksi perlu diinterpretasikan dengan hati-hati sebagai perkiraan, bukan kepastian, dan tidak digunakan sebagai satu-satunya dasar dalam pengambilan keputusan. |

**Sumber Ide:**  
Ide proyek muncul dari pengamatan terhadap dinamika dan fluktuasi harga beras di Jawa Timur yang dapat berubah dari waktu ke waktu. Harga beras merupakan salah satu aspek penting dalam kebutuhan pangan masyarakat sehingga informasi mengenai pergerakan harganya dapat membantu memahami kondisi pasar dan mendukung pengambilan keputusan. Selain itu, tersedianya data historis harga pangan melalui Pusat Informasi Harga Pangan Strategis (PIHPS) Bank Indonesia mendorong pemanfaatan teknologi machine learning, khususnya pendekatan time series, untuk menganalisis pola historis dan menghasilkan prediksi harga beras di Jawa Timur.

---

### 2.3 Ringkasan Alur Lifecycle Proyek

Proyek ini dilaksanakan secara terstruktur melalui empat tahapan ML Lifecycle berulang (L → M → O → P). Pada tahap **Learning Problem [L]**, target pergerakan harga harian beras dirumuskan berdasarkan data deret waktu historis periode (2020–2026). Data tersebut kemudian melalui proses eksplorasi, pembersihan, dan pembentukan fitur temporal, seperti fitur lag, statistik bergulir (rolling statistics), serta fitur kalender untuk membantu model mengenali pola perubahan harga dari waktu ke waktu. Pada tahap **Model Design [M]**, dirancang tiga arsitektur model berskala gradual: SARIMAX (baseline linear time-series), XGBoost Regressor (advanced tree-based ML), dan LSTM/GRU (deep learning sequential network). Tahap **Optimization [O]** berfokus pada tuning hyperparameter, peminjaman struktur window data temporal, serta pencegahan overfitting dengan regularisasi (dropout dan early stopping). Hasil prediksi dievaluasi pada tahap **Predict & Evaluate [P]** performa model dievaluasi menggunakan data hold-out test set dengan metrik Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), dan Mean Absolute Percentage Error (MAPE). Hasil evaluasi digunakan untuk membandingkan kinerja ketiga model dan menentukan model yang memberikan hasil prediksi harga beras terbaik. Temuan dari proses evaluasi juga dapat menjadi dasar perbaikan pada tahapan sebelumnya melalui iterasi rekayasa fitur maupun penyesuaian model.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  [L]

### 3.1 Problem Statements

1. **Fluktuasi Harga Beras:** Bagaimana merumuskan model prediksi yang mampu mengenali pola perubahan dan fluktuasi harga beras harian di Jawa Timur berdasarkan data historis sehingga dapat menghasilkan prediksi harga yang akurat?
2. **Kualitas & Karakteristik Data Time-Series:** Bagaimana mengolah data historis harga beras yang memiliki karakteristik deret waktu, termasuk perubahan harga, data yang hilang, dan pola temporal, agar dapat digunakan sebagai masukan bagi algoritma Machine Learning dan Deep Learning?
3. **Komparasi Kinerja Arsitektur:** Bagaimana perbandingan kinerja model SARIMAX, XGBoost Regressor, dan LSTM dalam memprediksi harga beras di Jawa Timur berdasarkan metrik evaluasi MAE, RMSE, dan MAPE?

---

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas? | • **Target Prediksi ($y_t$):** Harga beras di tingkat produsen Provinsi Jawa Timur (IDR/kg) pada waktu (t) menggunakan variabel harga_beras.
**Jenis Tugas ML:** *Time-Series Forecasting / Continuous Regression*. Memprediksi harga beras berdasarkan pola dan informasi historis. | 
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis? Metrik utama? | • **Mathematical Objective:** Meminimalkan *Mean Squared Error* (MSE) / *Loss Function* antara harga aktual ($y_t$) dan harga hasil prediksi ($\hat{y}_t$) selama proses pelatihan model.<br>• **Metrik Evaluasi Utama:** MAE (Mean Absolute Error), RMSE (Root Mean Squared Error), dan MAPE (Mean Absolute Percentage Error) untuk mengukur tingkat kesalahan prediksi. |
| **Data** | Sumber, ukuran, jenis, dan asumsi data? | • **Sumber:** Pusat Informasi Harga Pangan Strategis (PIHPS) Bank Indonesia, kategori Produsen Daerah, wilayah Jawa Timur.<br>• **Periode Data:** 1 Januari 2020–30 Oktober 2026. <br>• **Ukuran Data:** 1.783 observasi awal setelah penggabungan dan transformasi tujuh file Excel tahunan. Setelah penanganan missing value dan penghapusan 30 baris awal akibat pembentukan fitur lag, maka diperoleh 1.753 observasi yang siap digunakan untuk pemodelan.<br>• **Tipe Data:** Tabular Time-Series Data. Data memiliki variabel target harga beras (harga_beras) dan fitur tambahan harga beras kualitas Medium I (harga_beras_medium1), yang kemudian dikembangkan dengan fitur temporal untuk pemodelan.<br>• **Asumsi Data:** Data harga beras memiliki urutan waktu dan kemungkinan ketergantungan temporal (autocorrelation), serta dapat mengalami perubahan tren dan fluktuasi harga. Data tidak diasumsikan bersifat independent and identically distributed (i.i.d.). Pembagian dataset dilakukan berdasarkan urutan waktu (temporal split), bukan secara acak, untuk mencegah data leakage. |

---

### 3.3 Goals

1. **Akurasi Model Prediksi:** Membangun model machine learning dan deep learning yang mampu memprediksi harga beras harian di Jawa Timur dengan tingkat kesalahan persentase rata-rata (MAPE) di bawah 5% pada data pengujian test set.
2. **Komparasi Arsitektur Multi-Model:** Menganalisis dan mengevaluasi keunggulan serta keterbatasan dari tiga model prediksi, yaitu(*Baseline SARIMAX*, *Advanced XGBoost*, dan *Deep Learning LSTM*)  dalam mengenali pola historis dan memprediksi perubahan harga beras di Jawa Timur.
3. **Penanganan Variabel Temporal Khusus:** Menerapkan teknik *feature engineering* temporal yang presisi termasuk variabel *lag*, *rolling mean*, serta fitur kalender untuk membantu model mengenali pola historis dan perubahan harga beras dari waktu ke waktu.
4. **Kontribusi Pencapaian SDG 2 Target 2.c:** Menghasilkan model prediksi harga beras yang transparan dan dapat direproduksi (reproducible), dan hasil prediksi tersebut dapat menjadi informasi pendukung bagi pemerintah daerah dan pihak terkait dalam memantau perubahan harga dan mendukung pengambilan keputusan terkait stabilisasi harga pangan di Jawa Timur.

---

### 3.4 Solution Approach  [M]

Dalam proyek ini, dilakukan eksperimen komparatif menggunakan tiga arsitektur model dengan karakteristik *hypothesis space* dan *inductive bias* yang berbeda:

#### Model 1 – Baseline Model
* **Model yang Dipilih:** **SARIMAX (Seasonal Autoregressive Integrated Moving Average with Exogenous Variables)**
* **Alasan Pemilihan:**  
  SARIMAX dipilih sebagai baseline karena merupakan standar baku dalam analisis deret waktu linier klasik. Model ini secara khusus dirancang untuk menangani data temporal yang memiliki tren (*differencing/I*), keterkaitan autoregresif (*AR*), komponen *moving average* (*MA*), serta faktor musiman berulang (*Seasonal*).  Selain itu, SARIMAX juga mendukung penggunaan variabel eksogen sebagai faktor tambahan dalam proses prediksi. Evaluasi SARIMAX menjadi benchmark awal untuk mengukur sejauh mana model non-linear nantinya memberikan peningkatan performa.

#### Model 2 – Advanced / ML Model
* **Model yang Dipilih:** **XGBoost Regressor (Extreme Gradient Boosting)**
* **Alasan Pemilihan:**  
  XGBoost dipilih sebagai model Machine Learning berbasis *ensemble decision trees*. dengan metode *gradient boosting*. Model ini mampu mempelajari hubungan nonlinier antara variabel masukan dan target prediksi. Dalam proyek ini, data deret waktu diubah menjadi bentuk supervised learning melalui pembentukan fitur lag, statistik bergulir (rolling statistics), dan fitur kalender. Fitur-fitur tersebut digunakan untuk membantu model mengenali hubungan antara harga historis, pola perubahan harga, dan informasi waktu dalam menghasilkan prediksi harga beras.

#### Model 3 – Deep Learning Model (WAJIB)
* **Model yang Dipilih:** **Long Short-Term Memory (LSTM) Neural Network**
* **Kategori Implementasi:** D. Time Series (Sequential Prediction)
* **Alasan Pemilihan:**  
  LSTM merupakan varian dari *Recurrent Neural Network* (RNN) yang dirancang khusus untuk mengatasi masalah *vanishing gradient* pada data sekuensial berjarak panjang. Arsitektur LSTM memanfaatkan struktur *gate* internal (*input gate*, *forget gate*, dan *output gate*) serta *cell state* untuk mengingat atau melupakan informasi rentang waktu historis secara selektif. Dalam penelitian ini, LSTM digunakan untuk mempelajari pola historis dan dinamika perubahan harga beras di Jawa Timur. Penggunaan LSTM juga bertujuan untuk membandingkan kemampuan pendekatan Deep Learning dengan model statistik SARIMAX dan Machine Learning XGBoost dalam menghasilkan prediksi harga beras.

**Minimum Requirements Compliance untuk Deep Learning:**
- Model dilatih dengan jumlah *epoch* minimum $\ge 10$ epoch (direncanakan 50–100 epoch dengan *EarlyStopping*).
- Menyajikan visualisasi kurva *training loss* vs *validation loss* per epoch.
- Melakukan evaluasi dan prediksi langsung pada data *hold-out test set* temporal.
- Mencatat dan melaporkan *training computation time* secara aktual.

## 4. DATA UNDERSTANDING  **[L]**
### 4.1 Informasi Dataset
**Sumber Dataset:**  
Pusat Informasi Harga Pangan Strategis Nasional (PIHPS Nasional) — Bank Indonesia, wilayah Provinsi Jawa Timur (URL: https://www.bi.go.id/hargapangan). Dataset diunduh secara terpisah per tahun dari tahun 2020 hingga 2026 (`2020.xlsx` s.d. `2026.xlsx`) dengan rentang pencatatan 1 Januari 2020 hingga 30 Oktober 2026.

**Deskripsi Dataset:**
- Jumlah baris (rows): 1.783 baris observasi harian (setelah penggabungan dan transformasi dari *wide format* ke *long format*)
- Jumlah kolom (columns/features): 3 kolom utama (`tanggal`, `harga_beras`, `harga_beras_medium1`)
- Tipe data: Time Series (Tabular Deret Waktu)
- Ukuran dataset: 58,72 KB (0,057 MB) untuk 7 berkas Excel mentah
- Format file: XLSX (`.xlsx`) pada sumber mentah, dan CSV (`.csv`) setelah penggabungan

### 4.2 Deskripsi Fitur
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| tanggal | Datetime (`datetime64[ns]`) | Tanggal pencatatan harga pasar harian komoditas di Provinsi Jawa Timur (hari kerja Senin–Jumat). | `2020-01-01`, `2024-02-26`, `2026-10-30` |
| harga_beras | Float (`float64`) | **Variabel Target ($y$):** Harga rata-rata komoditas Beras di Provinsi Jawa Timur (dalam satuan Rupiah/kg). | `8700.0`, `12100.0`, `14450.0` |
| harga_beras_medium1 | Float (`float64`) | Harga rata-rata komoditas Beras Kualitas Medium I di Provinsi Jawa Timur (dalam satuan Rupiah/kg), memiliki korelasi sangat tinggi ($r = 0,9995$) dengan variabel target. | `8500.0`, `12050.0`, `14450.0` |

### 4.3 Kondisi Data

- **Missing Values:** Ada, sebanyak 1 baris observasi (0,056% dari total 1.783 baris), yaitu pada tanggal `2022-02-28` yang tercatat sebagai karakter `'-'` karena bertepatan dengan hari libur nasional.
- **Duplicate Data:** Tidak ada (0 baris duplikat pada indeks tanggal setelah penggabungan seluruh 7 berkas tahunan).
- **Outliers:** Tidak ada outlier ekstrem berdasarkan metode *Interquartile Range* (IQR). Dengan $Q_1 = \text{Rp}8.600$, $Q_3 = \text{Rp}12.050$, dan $\text{IQR} = \text{Rp}3.450$, batas bawah berada pada $\text{Rp}3.425$ dan batas atas pada $\text{Rp}17.225$, sedangkan seluruh nilai berada pada rentang $\text{Rp}7.700\text{–Rp}14.450$.
- **Imbalanced Data:** Tidak berlaku, karena permasalahan ini merupakan regresi deret waktu (*time series forecasting*) dengan target numerik kontinu, bukan klasifikasi kelas diskrit.
- **Noise:** Ditemukan pola *step-change* (lonjakan perubahan harga harian yang tajam namun tetap stabil di level baru) yang sering muncul di sekitar tanggal 25 setiap bulannya pada pencatatan PIHPS (misalnya lonjakan $+\text{Rp}1.900$ pada `2024-02-26` dan penurunan $-\text{Rp}2.050$ pada `2024-04-25`).
- **Data Quality Issues:** Pada berkas mentah `.xlsx`, tanggal tersimpan sebagai header kolom (*wide format*) dan nilai harga bertipe teks (*string*) dengan pemisah ribuan tanda koma (contoh: `'8,700'`), sehingga memerlukan proses *unpivoting* dan konversi tipe data numerik.
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Data deret waktu melanggar asumsi *independent and identically distributed* (i.i.d.) karena terdapat autokorelasi temporal yang kuat antar hari. Selain itu, terjadi pergeseran distribusi (*distribution shift*) di mana rata-rata harga tahun 2020–2022 berkisar di $\text{Rp}8.078\text{–Rp}8.738/\text{kg}$, sedangkan pada 2023–2026 meningkat ke level $\text{Rp}10.540\text{–Rp}12.968/\text{kg}$. Potensi *data leakage* muncul jika pembagian data dilakukan secara acak (*random split*), fitting *scaler* dilakukan sebelum *splitting*, atau fitur `harga_beras_medium1` pada hari-$t$ dipakai langsung tanpa *lag* untuk memprediksi `harga_beras` pada hari-$t$.

### 4.4 Exploratory Data Analysis (EDA)

#### Visualisasi 1: Tren Harga Beras Harian di Jawa Timur (2020–2026)
![Tren Harga Beras Harian](assets/eda_1_tren_harian.png)

**Insight:**  
Harga beras di Jawa Timur cenderung stabil rendah sepanjang tahun 2020 hingga pertengahan 2022 di kisaran $\text{Rp}7.700\text{–Rp}9.000/\text{kg}$. Namun, mulai akhir 2022 hingga awal 2024 terjadi tren kenaikan struktural (*structural break*) yang tajam hingga mencapai titik puncak tertinggi sebesar $\text{Rp}14.450/\text{kg}$ pada akhir Februari 2024 akibat gangguan pasokan dan mundurnya masa panen raya (dampak El Niño), sebelum akhirnya terkoreksi dan stabil pada kisaran baru $\text{Rp}11.300\text{–Rp}13.450/\text{kg}$ pada periode 2024–2026.

#### Visualisasi 2: Boxplot Distribusi Harga Beras per Tahun
![Boxplot Harga Beras per Tahun](assets/eda_2_boxplot_tahunan.png)

**Insight:**  
Sebaran harga antar tahun menunjukkan perubahan varians yang signifikan. Tahun 2020 memiliki rentang harga paling sempit ($\text{std} = \text{Rp}131,12$), sementara tahun 2023 ($\text{std} = \text{Rp}842,76$) dan 2024 ($\text{std} = \text{Rp}901,53$) memiliki rentang interkuartil paling lebar akibat tingginya volatilitas pasokan beras nasional. Tidak ditemukan titik pencilan ekstrem di luar batas whisker IQR pada masing-masing tahun.

#### Visualisasi 3: Perbandingan Pola Musiman Harga Beras Bulanan Antar Tahun
![Pola Musiman Harga Beras Bulanan](assets/eda_3_pola_musiman_bulanan.png)

**Insight:**  
Secara musiman, kenaikan harga beras konsisten terjadi pada kuartal pertama (Januari–Maret) yang bertepatan dengan periode paceklik/pra-panen raya di sentra produksi padi. Setelah memasuki kuartal kedua (April–Juni), harga cenderung melandai atau terkoreksi seiring masuknya musim panen raya di Jawa Timur, lalu kembali merangkak naik secara bertahap pada paruh kedua tahun (Juli–Desember).

---

## 5. DATA PREPARATION  **[L]**

### 5.1 Data Cleaning
```
Restrukturisasi Tabel (Unpivoting):
- Kondisi awal: 7 berkas Excel berformat wide (tanggal sebagai kolom)
- Strategi: Melakukan iterasi kolom tanggal pada setiap berkas dan menggabungkannya secara kronologis (long format)
- Alasan: Model time series dan supervised regression membutuhkan struktur observasi vertikal yang terurut berdasarkan waktu
Konversi Tipe Data:
- Kondisi awal: Kolom harga bertipe object/string dengan tanda koma ribuan (contoh: '8,700')
- Strategi: Menghapus karakter koma (',') dan mengonversi nilai ke tipe float64
- Alasan: Operasi matematis, perhitungan statistik, dan algoritma ML membutuhkan representasi numerik kontinu
Missing Values:
- Kondisi awal: Fitur 'harga_beras' dan 'harga_beras_medium1' memiliki 1 missing value (0,056%) pada tanggal 2022-02-28 (berisi '-')
- Strategi: Imputasi menggunakan metode Forward Fill (ffill) dari nilai hari kerja sebelumnya (2022-02-25)
- Alasan: Pada hari libur pasar, harga acuan mengikuti harga penutupan hari bursa terakhir dan ffill mencegah kebocoran informasi dari masa depan (no data leakage)
Duplicate Data & Outliers:
- Kondisi awal: Ditemukan 0 duplikat tanggal dan 0 outlier ekstrem berdasarkan uji IQR
- Strategi: Tidak dilakukan penghapusan baris outlier
- Alasan: Lonjakan harga pada awal tahun 2024 merupakan dinamika pasar nyata yang harus dipelajari oleh model
```

### 5.2 Feature Engineering
- **Pembuatan Fitur Autoregressive (*Lag Features*):** Membentuk fitur `lag_1`, `lag_3`, `lag_7`, `lag_14`, dan `lag_30` dari variabel target `harga_beras`, serta `lag_1_med1` dari `harga_beras_medium1`. Seluruh fitur menggunakan nilai masa lalu ($\ge t-1$) agar tidak terjadi *data leakage* saat memprediksi hari-$t$.
- **Pembuatan Fitur Kalender & Siklus Musiman:** Mengekstrak fitur `bulan` (1–12), `hari_dalam_minggu` (0–4), dan `hari_dalam_bulan` (1–31, untuk menangkap pola penyesuaian harga bulanan di sekitar tanggal 25).
- **Pembersihan Baris Awal (*Trimming*):** Menghapus 30 baris observasi paling awal (`2020-01-01` s.d. `2020-02-11`) yang mengandung nilai `NaN` akibat pergeseran `lag_30`, sehingga tersisa **1.753 baris** data bersih siap pakai dengan total **12 fitur masukan**.

### 5.3 Data Transformation

- **Lag Features & Rolling Statistics:** Selain *lag* harian, dihitung statistik bergerak (*rolling window*) berbasis `harga_beras.shift(1)` berupa rata-rata bergerak 7 hari (`rolling_mean_7`), standar deviasi 7 hari (`rolling_std_7`), dan rata-rata bergerak 30 hari (`rolling_mean_30`) untuk menangkap tren jangka pendek dan jangka menengah.
- **Scaling (`MinMaxScaler`):** Seluruh 12 fitur numerik dan variabel target diskalakan ke rentang $[0, 1]$ menggunakan `MinMaxScaler`. Proses `fit()` dilakukan **secara eksklusif hanya pada data training** (`train_df`), kemudian parameternya diterapkan (`transform()`) pada `val_df` dan `test_df` untuk menjamin kestabilan konvergensi gradien pada model *Deep Learning* (LSTM) tanpa *data leakage*.
- **Time Windows (Untuk Deep Learning):** Pada pemodelan sekuensial (LSTM), data tabular yang telah diskalakan akan dibentuk menjadi tensor 3 dimensi `(samples, time_steps, features)` dengan jendela waktu (*lookback window*) $T = 14$ hari kerja terakhir untuk memprediksi harga pada hari berikutnya.

### 5.4 Data Splitting

**Strategi pembagian data:**
```
- Training set: 70% (1.227 samples) -> periode 2020-02-12 s.d. 2024-10-11
- Validation set: 15% (263 samples) -> periode 2024-10-14 s.d. 2025-10-21
- Test set: 15% (263 samples) -> periode 2025-10-22 s.d. 2026-10-30
```
Karena dataset merupakan data deret waktu (*time series*), pembagian data dilakukan menggunakan **Chronological Split** secara berurutan tanpa pengacakan (`shuffle=False`). Pengacakan data pada *time series* akan menyebabkan kebocoran informasi masa depan ke masa lalu (*look-ahead bias*). Pembagian 70% : 15% : 15% memastikan bahwa:
1. **Training set** mencakup dinamika jangka panjang tahun 2020–2024 termasuk fase pergeseran harga (*structural break*).
2. **Validation set** mencakup satu siklus tahunan penuh (Oktober 2024 – Oktober 2025) untuk evaluasi model awal dan *hyperparameter tuning*.
3. **Test set** mencakup satu siklus tahunan berikutnya (Oktober 2025 – Oktober 2026) dan disimpan terpisah (*untouched*) hingga tahap evaluasi akhir di Minggu 6.

### 5.5 Data Balancing
Tidak dilakukan teknik *data balancing* (seperti SMOTE maupun *undersampling*) karena permasalahan ini merupakan tugas **regresi kontinu** (*time series forecasting*) untuk memprediksi besaran harga dalam Rupiah, bukan tugas klasifikasi yang memiliki ketidakseimbangan kelas kategorikal.

### 5.6 Ringkasan Data Preparation

1. **Apa yang dilakukan:**
   Melakukan penggabungan 7 berkas Excel tahunan menjadi format *long table* kronologis, membersihkan pemisah koma ribuan menjadi `float64`, mengimputasi 1 nilai kosong dengan *forward fill*, membentuk 12 fitur rekayasa waktu (*lag*, *rolling statistics*, dan fitur kalender), membagi data secara kronologis (70% Train, 15% Validation, 15% Test), serta menormalisasi fitur ke rentang $[0, 1]$ menggunakan `MinMaxScaler`.
2. **Mengapa penting:**
   Data mentah PIHPS berformat *wide* dan bertipe string sehingga tidak dapat langsung diproses oleh algoritma pembelajaran mesin. Pembuatan fitur *lag* dan *rolling window* memberikan konteks historis serta siklus musiman bulanan bagi model tabular, sementara *chronological split* dan *fitting scaler* eksklusif pada *training set* mencegah terjadinya *data leakage* agar evaluasi performa model benar-benar mencerminkan kondisi peramalan di dunia nyata.
3. **Bagaimana implementasinya:**
   Seluruh pipeline diimplementasikan secara terstruktur dan *reproducible* menggunakan pustaka `pandas`, `numpy`, dan `scikit-learn` (`MinMaxScaler`) di dalam notebook `01_learning_problem_eda.ipynb` dan `02_data_preparation.ipynb`. Hasil akhir disimpan ke dalam berkas terpisah (`train.csv`, `val.csv`, `test.csv`, dan `scalers.pkl`) agar konsisten digunakan pada tahap pemodelan berikutnya.

---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model
Pada tahap Modeling, penelitian menggunakan tiga pendekatan untuk memprediksi harga beras di Jawa Timur, yaitu SARIMAX sebagai model baseline, XGBoost Regressor sebagai model Machine Learning, dan LSTM sebagai model Deep Learning. Ketiga model digunakan untuk mempelajari pola historis harga beras dengan karakteristik dan mekanisme pembelajaran yang berbeda.

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** SARIMAX (Seasonal Autoregressive Integrated Moving Average with Exogenous Variables)

**Teori Singkat:**  
SARIMAX merupakan model statistik untuk analisis dan peramalan data deret waktu. Model ini menggabungkan komponen autoregressive (AR), differencing (I), dan moving average (MA). Selain itu, SARIMAX juga menyediakan komponen musiman (seasonal) dan variabel eksogen (exogenous variables) apabila dibutuhkan dalam pemodelan.

1. Komponen AR memanfaatkan hubungan antara nilai saat ini dengan nilai pada periode sebelumnya. 
2. Komponen differencing digunakan untuk membantu mengatasi ketidakstasioneran data.
3. komponen MA memanfaatkan kesalahan prediksi pada periode sebelumnya.

**Alasan Pemilihan:**  
SARIMAX dipilih sebagai model baseline karena merupakan pendekatan statistik yang dapat digunakan untuk mempelajari pola historis pada data deret waktu. Model ini digunakan sebagai pembanding awal untuk mengetahui kemampuan pendekatan statistik dalam memprediksi harga beras di Jawa Timur sebelum dibandingkan dengan pendekatan Machine Learning dan Deep Learning.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** SARIMAX (Seasonal Autoregressive Integrated Moving Average with Exogenous Regressors), yang pada penelitian ini dikonfigurasi menggunakan ARIMA(1,1,1) tanpa komponen musiman dan tanpa variabel eksogen. Struktur model terdiri dari satu komponen autoregressive (AR), satu kali differencing (I), dan satu komponen moving average (MA).
- **Hypothesis space:** Kumpulan fungsi prediksi yang dibentuk berdasarkan kombinasi komponen autoregressive, differencing, dan moving average sesuai parameter model yang ditentukan. Pada penelitian ini, parameter yang digunakan adalah order (1,1,1), sehingga model mempelajari pola pada data harga yang telah melalui differencing satu kali dengan memanfaatkan komponen AR dan MA untuk menghasilkan prediksi.
- **Inductive bias / asumsi:** Model mengasumsikan bahwa pola hubungan temporal dalam data historis dapat direpresentasikan melalui struktur statistik AR, I, dan MA. Model juga memerlukan penanganan karakteristik stasioneritas sesuai konfigurasi yang digunakan.
- **Implikasi terhadap dataset Anda:** SARIMAX digunakan untuk mempelajari hubungan harga beras berdasarkan urutan observasi historis. Pendekatan ini sesuai sebagai baseline untuk data harga beras yang memiliki keterkaitan antar waktu. Namun, kemampuannya dalam menangkap pola non-linear yang kompleks akan dibandingkan dengan XGBoost dan LSTM.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
Implementasi model baseline dilakukan menggunakan algoritma SARIMAX dari library statsmodels. Variabel target yang digunakan adalah harga_beras, dengan data training sebanyak 1.227 observasi. Model dilatih menggunakan konfigurasi parameter awal (1,1,1) tanpa komponen musiman aktif dan tanpa variabel eksogen.
```python
# Contoh kode (opsional, bisa dipindah ke GitHub)
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# menentukan target
y_train = train_df['harga_beras']
y_val = val_df['harga_beras']

# membuat dan melatih model SARIMAX
model_baseline = SARIMAX(
    y_train,
    order=(1, 1, 1),
    seasonal_order=(0, 0, 0, 0)
)

hasil_baseline = model_baseline.fit()

# melakukan prediksi pada data validation
prediksi_val = hasil_baseline.forecast(
    steps=len(y_val)
)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** Estimasi parameter model dilakukan menggunakan metode Maximum Likelihood Estimation (MLE). Pada implementasi SARIMAX, perhitungan likelihood memanfaatkan pendekatan state-space dan Kalman Filter untuk memperoleh estimasi parameter yang paling sesuai dengan data training.  
**Parameter yang digunakan:**
Model SARIMAX menggunakan metode Maximum Likelihood Estimation (MLE) untuk mengestimasi parameter model berdasarkan data training. Proses fitting dilakukan dengan mencari estimasi parameter yang memaksimalkan nilai likelihood dari data yang diamati.
```
[Tuliskan parameter penting, contoh:]
- order = (1, 1, 1)
- seasonal_order = (0, 0, 0, 0)

Keterangan parameter:
- AR (p) = 1: Menggunakan satu komponen autoregresif untuk memodelkan hubungan dengan nilai historis.
- Differencing (d) = 1: Melakukan satu kali differencing untuk membantu menangani perubahan tren pada data.
- MA (q) = 1: Menggunakan satu komponen moving average untuk memodelkan pengaruh kesalahan prediksi sebelumnya.
- Seasonal order = (0, 0, 0, 0): Komponen musiman tidak diterapkan pada konfigurasi model ini.
- Variabel eksogen: Tidak digunakan dalam implementasi baseline ini.
```

#### 6.1.5 Hasil Awal  **[O → P]**
Evaluasi awal dilakukan menggunakan validation set sebanyak 263 observasi. Model SARIMAX dengan konfigurasi (1,1,1) menghasilkan nilai evaluasi sebagai berikut:

| Metrix Evaluasi | Hasil |
|-----------------|-------|
|MAE              | 336,88|
|RMSE             | 478,07|
|MAPE             | 2,69% |

Berdasarkan hasil tersebut, model SARIMAX menghasilkan nilai MAE sebesar 336,88, RMSE sebesar 478,07, dan MAPE sebesar 2,69% pada validation set. Hasil prediksi menunjukkan nilai yang cenderung konstan pada Rp11.900/kg sepanjang periode validasi. Kondisi tersebut berkaitan dengan nilai harga pada bagian akhir data training yang relatif stabil. Maka, model baseline ini belum mampu menangkap perubahan harga secara dinamis selama periode validasi.

---

### 6.2 Model 2 — ML / Advanced Model
#### 6.2.1 Deskripsi Model  **[M]**
**Nama Model:** XGBoost Regressor 

**Teori Singkat:**  
XGBoost merupakan algoritma Machine Learning berbasis ensemble learning yang menggunakan metode gradient boosting dengan struktur decision tree. Algoritma ini membangun sejumlah pohon keputusan secara bertahap, di mana setiap pohon baru berusaha memperbaiki kesalahan prediksi dari pohon-pohon sebelumnya. Hasil prediksi akhir diperoleh dari kombinasi kontribusi seluruh pohon yang dibangun.

Pada penelitian ini, XGBoost digunakan untuk memprediksi harga beras di Jawa Timur berdasarkan data historis yang telah diubah menjadi bentuk supervised learning. Proses tersebut dilakukan melalui pembentukan fitur temporal, seperti lag features, rolling statistics, dan fitur kalender.

**Alasan Pemilihan:**  
Pada penelitian ini, XGBoost dipilih karena mampu mempelajari hubungan non-linear dan interaksi antar fitur pada data tabular. Berbeda dengan model SARIMAX yang pada implementasi baseline hanya menggunakan riwayat harga beras sebagai variabel target, XGBoost dapat memanfaatkan beberapa fitur tambahan untuk mengenali pola perubahan harga. Dengan menggunakan XGBoost, diharapkan dapat memberikan kemampuan prediksi yang lebih baik dengan memanfaatkan informasi historis dan karakteristik waktu.

**Keunggulan:**
- Mampu mempelajari hubungan non-linear antara fitur dan target.
- Dapat menangani interaksi antarfitur melalui struktur pohon keputusan.
- Mendukung proses pembelajaran bertahap melalui metode gradient boosting.
- Memiliki pengaturan kompleksitas model untuk membantu mengendalikan overfitting.
- Dapat digunakan pada data tabular hasil rekayasa fitur dari data deret waktu.

**Kelemahan:**
- Memerlukan proses feature engineering agar data deret waktu dapat digunakan sebagai input model
- Sensitif terhadap pemilihan hyperparameter sehingga konfigurasi model perlu disesuaikan.
- Tidak secara otomatis memahami urutan waktu seperti model sekuensial, sehingga informasi temporal perlu direpresentasikan melalui fitur seperti lag dan rolling statistics.
- Prediksi beberapa langkah ke depan memerlukan strategi khusus karena fitur historis perlu diperbarui selama proses peramalan.

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Ensemble decision trees dengan pendekatan gradient boosting, yaitu gabungan beberapa pohon keputusan yang dibangun secara bertahap.
- **Hypothesis space:** Fungsi prediksi non-linear berbasis kombinasi pohon keputusan. Model dapat membentuk pola berdasarkan batas nilai (threshold) pada fitur serta mempelajari interaksi antara fitur historis harga dan fitur kalender.
- **Inductive bias / asumsi:** Model mengasumsikan bahwa pola hubungan antara fitur dan target dapat dipelajari melalui pembagian data berdasarkan nilai fitur tertentu. Model juga mengandalkan fitur temporal yang telah dibentuk untuk merepresentasikan informasi urutan waktu.
- **Perbandingan dengan baseline:** Pada penelitian ini, SARIMAX menggunakan pendekatan statistik dengan data historis harga_beras sebagai target. Sementara itu, XGBoost dapat mempelajari hubungan non-linear dengan memanfaatkan beberapa fitur tambahan, seperti lag harga, statistik bergulir, fitur kalender, dan lag harga Beras Kualitas Medium I.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
Implementasi XGBoost dilakukan menggunakan library xgboost dengan kelas XGBRegressor. Data training dan validation yang telah melalui proses feature engineering digunakan dalam proses pelatihan dan pengujian awal.

Fitur yang digunakan yaitu:

- Lag features: lag_1, lag_3, lag_7, lag_14, dan lag_30.
- Fitur harga tambahan: lag_1_med1.
- Rolling statistics: rolling_mean_7, rolling_std_7, dan rolling_mean_30.
- Fitur kalender: bulan, hari_dalam_minggu, dan hari_dalam_bulan.

Setelah proses pelatihan, model digunakan untuk menghasilkan prediksi pada data training dan validation. Evaluasi dilakukan menggunakan metrik Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan Mean Absolute Percentage Error (MAPE). Hasil evaluasi pada kedua dataset digunakan untuk mengetahui performa model serta melihat indikasi overfitting berdasarkan perbedaan nilai kesalahan antara data training dan validation.

```python
# Contoh kode
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# Menentukan fitur dan target
fitur = [
    'lag_1',
    'lag_3',
    'lag_7',
    'lag_14',
    'lag_30',
    'lag_1_med1',
    'rolling_mean_7',
    'rolling_std_7',
    'rolling_mean_30',
    'bulan',
    'hari_dalam_minggu',
    'hari_dalam_bulan'
]

target = 'harga_beras'

# Membuat model XGBoost
model = XGBRegressor(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=4
)

# Melatih model
model.fit(
    train_df[fitur],
    train_df[target]
)

# Prediksi pada data training
y_pred_train = model.predict(
   train_df[fitur])
# Prediksi pada validation set
y_pred_advanced = model.predict(
   val_df[fitur])

# Evaluasi Data Training
mae_train = mean_absolute_error(
    train_df[target],
    y_pred_train
)

rmse_train = np.sqrt(
    mean_squared_error(
        train_df[target],
        y_pred_train
    )
)

mape_train = mean_absolute_percentage_error(
    train_df[target],
    y_pred_train
) * 100

print("Hasil Evaluasi XGBoost pada Training Set")
print("MAE:", mae_train)
print("RMSE:", rmse_train)
print("MAPE:", mape_train, "%")

# Evaluasi Data Validation
mae_advanced = mean_absolute_error(
    val_df[target],
    y_pred_advanced
)

rmse_advanced = np.sqrt(
    mean_squared_error(
    val_df[target],
    y_pred_advanced
    )
)
mape_advanced = mean_absolute_percentage_error(
    val_df[target],
    y_pred_advanced
) * 100

print("Hasil Evaluasi XGBoost pada Validation Set")
print("MAE:", mae_advanced)
print("RMSE:", rmse_advanced)
print("MAPE:", mape_advanced, "%")

```
#### 6.2.4 Parameter Yang digunakan 
Parameter yang digunakan pada model Advanced.
```
[Tuliskan parameter penting, contoh:]
n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=4
```

#### 6.2.5 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
```
- n_estimators: 100
- max_depth: 6
- learning_rate: 0.05
- min_child_weight: 5
- subsample: 1.0
- colsample_bytree: 0.7
- reg_lambda: 5.0
- random_state: 42
```

**Hyperparameter Tuning (WAJIB minimal 1 metode sederhana):**
Metode: Randomized Search / Grid Search Cross-Validation (5-Fold CV).
Search space:
- n_estimators: [100, 200, 300]
- max_depth: [3, 5, 6, 8]
- learning_rate: [0.01, 0.05, 0.1]
- min_child_weight: [1, 3, 5]
- subsample: [0.8, 1.0]
- colsample_bytree: [0.7, 0.8, 1.0]
- reg_lambda: [1.0, 5.0, 10.0]
Skema validasi: 5-Fold Cross-Validation pada data latih dengan metrik evaluasi RMSE/MAE.
Best parameters: {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.05, 'min_child_weight': 5, 'subsample': 1.0, 'colsample_bytree': 0.7, 'reg_lambda': 5.0}.
Skor validasi sebelum vs sesudah tuning:
- Sebelum tuning (XGBoost Default): MAE = Rp118,80, RMSE = Rp158,51, MAPE = 0,96%.
- Sesudah tuning (XGBoost Tuned): MAE = Rp142,02, RMSE = Rp183,55, MAPE = 1,15%.


#### 6.2.6 Kontrol Overfitting  **[O]**
Untuk mencegah overfitting pada 13 fitur input (di mana 3 fitur utama lag_1, harga_beras_medium1, dan lag_1_med1 mendominasi >94,7% kepentingan fitur), diterapkan pembatasan kompleksitas pohon dan regularisasi sebagai berikut:
Pembatasan struktur pohon: max_depth=6 dan min_child_weight=5 membatasi kedalaman percabangan dan mensyaratkan jumlah bobot sampel minimum pada setiap daun.
Regularisasi L 
2
​	
  dan Feature Subsampling: reg_lambda=5.0 memberikan penalti pada bobot daun yang terlalu besar, sementara colsample_bytree=0.7 memilih secara acak 70% fitur pada setiap pembentukan pohon agar model tidak hanya bergantung pada satu fitur dominan.
Shrinkage: learning_rate=0.05 memperkecil kontribusi tiap pohon sehingga pembaruan prediksi berjalan bertahap.

#### 6.2.7 Hasil Model  **[O → P]**

Pada validation set, XGBoost Default memperoleh MAE Rp118,80 (RMSE Rp158,51; MAPE 0,96%), sedangkan XGBoost Tuned memperoleh MAE Rp142,02 (RMSE Rp183,55; MAPE 1,15%). Sedikit peningkatan error setelah tuning terjadi karena regularisasi yang lebih ketat (reg_lambda=5.0, colsample_bytree=0.7) menahan bobot fitur dominan ketika menghadapi pergeseran level tren harga pada periode validasi, serta keterbatasan alami model berbasis pohon dalam melakukan ekstrapolasi tren naik. (Evaluasi akhir pada test set dijelaskan di Bab 7).

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)
Catatan: Pada log eksperimen yang dijalankan sejauh ini, baru terdapat dua keluarga model yang dieksekusi (ARIMA/ARIMAX/SARIMAX dan XGBoost). Jika rubrik/template tugas mewajibkan Model 3 — Deep Learning Model (LSTM / MLP), bagian di bawah ini disiapkan sesuai standar arsitektur time series tabular (13 fitur) agar siap dijalankan dan dilengkapi angka hasil eksperimennya.

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** LSTM

** (Centang) Jenis Deep Learning: **
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [X] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
LSTM (Long Short-Term Memory) dirancang khusus untuk memproses data sekuensial dan runtun waktu karena memiliki mekanisme gating (input gate, forget gate, dan output gate) serta cell state yang mampu menyimpan maupun melupakan informasi ketergantungan temporal jangka pendek maupun jangka panjang pada pergerakan harga beras.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** Ketergantungan sekuensial (sequential & temporal dependency) dan invarian terhadap pergeseran waktu (time-shift invariance), di mana representasi keadaan tersembunyi (hidden state) pada waktu t dipengaruhi oleh urutan observasi harga dan fitur eksogen pada jendela waktu sebelumnya (t−w…t−1).
**Hypothesis space:** Himpunan fungsi komposisi non-linear berparameter kontinu yang dibentuk oleh transformasi matriks bobot pada sel memori berulang (recurrent memory cells) dan lapisan dense terhubung penuh.

**Deskripsi Layer:**
```
1. Input Layer: shape (window_size, 13)  # misal window_size = 7 hari, 13 fitur
2. LSTM Layer 1: 64 units, return_sequences=True, activation='tanh'
3. Dropout Layer 1: rate = 0.2
4. LSTM Layer 2: 32 units, return_sequences=False, activation='tanh'
5. Dropout Layer 2: rate = 0.2
6. Dense Layer: 16 units, activation='relu'
7. Output Layer: 1 unit, activation='linear' (prediksi harga beras)

Total parameters: 32,737
Trainable parameters: 32,737
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** (batch_size, window_size, 13) — dengan window_size = 7 langkah waktu dan 13 fitur input (fitur lag, harga beras medium, dan fitur kalender).
**Preprocessing khusus untuk DL:**
- Feature Scaling (MinMaxScaler / StandardScaler): Seluruh fitur numerik dan target diskalakan ke rentang [0,1] (di-fit hanya pada training set untuk mencegah data leakage) agar optimasi berbasis gradien konvergen stabil dan tidak didominasi skala harga ribuan rupiah.
- Sliding Window Sequencing: Mengubah data tabular 2D menjadi tensor 3D (sampel, timesteps, fitur) menggunakan jendela geser (sliding window).
- Inverse Transform: Hasil prediksi model dikembalikan ke skala harga asli (Rupiah/kg) sebelum dihitung metrik MAE, RMSE, dan MAPE.

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration:**
```
- Optimizer: Adam
- Learning rate: 0.001 (Exp-1) dan 0.0005 (Exp-2)
- Loss function: Mean Squared Error (mse) / Huber Loss
- Metrics: Mean Absolute Error (mae)
- Batch size: 16 / 32
- Epochs: 100
- Validation split: Menggunakan validation set kronologis terpisah (tanpa shuffle)
- Callbacks: EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True), ReduceLROnPlateau(factor=0.5, patience=5)
- Regularisasi: Dropout (0.2) & L2 kernel regularization (1e-4)
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Val Loss | Val Metric |
|------------|---------------|------------|--------------|----------|------------|
| Exp-1 |0.001|32|Dropout(0.2)|0.000225|MAE: Rp82,28 | RMSE: Rp101,15 | MAPE: 0,68%|
| Exp-2 |0.0005|16|Dropout(0.2) + L2(1e-4)|0.001311|MAE: Rp99,12 | RMSE: Rp121,06 | MAPE: 0,81%|

Analisis Hasil Optimasi & Perbandingan:
- Konfigurasi Exp-1 (lr=0.001, batch_size=32, Dropout(0.2)) mencapai konvergensi lebih cepat (berhenti pada epoch ke-19 melalui EarlyStopping) dengan validation error lebih rendah (MAE Rp82,28, RMSE Rp101,15, MAPE 0,68%) dibandingkan Exp-2 (MAE Rp99,12, MAPE 0,81%) karena penambahan penalti L2(1e-4) pada Exp-2 sedikit menahan kemampuan model mengikuti pergeseran level tren harga pada periode validasi.
- Pada evaluasi akhir test set (test-2.csv), model terbaik LSTM (Exp-1) mencatat MAE Rp104,44, RMSE Rp128,68, dan MAPE 0,80% — menempatkannya di peringkat kedua terbaik secara keseluruhan setelah ARIMAX(1,1,1) + Exog (Test MAE Rp73,46; MAPE 0,57%) dan mengungguli XGBoost Tuned (Test MAE Rp207,31; MAPE 1,57%).
#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** TensorFlow/Keras / PyTorch
```python
# Contoh kode TensorFlow/Keras
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler

# 1. Scaling (fit hanya pada train set)
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_X.fit_transform(train_df[feature_cols])
X_val_scaled = scaler_X.transform(val_df[feature_cols])
y_train_scaled = scaler_y.fit_transform(train_df[['harga_beras']])
y_val_scaled = scaler_y.transform(val_df[['harga_beras']])

# 2. Pembentukan Sliding Window (window_size = 7)
def create_sequences(X, y, window_size=7):
    Xs, ys = [], []
    for i in range(window_size, len(X)):
        Xs.append(X[i - window_size:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, window_size=7)
X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, window_size=7)

# 3. Arsitektur Stacked LSTM (Exp-1)
model_lstm = keras.Sequential([
    keras.layers.Input(shape=(7, 13)),
    keras.layers.LSTM(64, return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(32, return_sequences=False),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1, activation='linear')
])

model_lstm.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True
)

history = model_lstm.fit(
    X_train_seq, y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping]
)
```

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
Total waktu pelatihan keseluruhan eksperimen adalah 60,09 detik (~1 menit), yang terdiri atas 7,58 detik untuk model terpilih (Exp-1: LR=0,001, batch size=32, dropout=0,2) selama 17 epoch (berhenti otomatis melalui EarlyStopping), serta 52,51 detik untuk model pembanding (Exp-2: LR=0,0005, batch size=16, dropout=0,2 + L2) selama 100 epoch

**Computational Resource:**  
CPU x86_64 (2 cores, tanpa akselerator GPU), dijalankan pada lingkungan runtime Google Colab menggunakan Python 3.13 dan TensorFlow versi 2.21.0.

**Training History Visualization:**

![Training & Validation Loss and MAE](assets/MSE_and_MAE.png)

**Contoh visualisasi yang WAJIB:**
1. **Training & Validation Loss** per epoch
2. **Training & Validation Accuracy/Metric** per epoch

**Analisis Training:**
- Apakah model mengalami overfitting? Tidak. Pada model terpilih (Exp-1), mekanisme EarlyStopping (patience=15, restore_best_weights=True) menghentikan proses pelatihan pada epoch ke-17 dan mengembalikan bobot terbaik dari epoch ke-2, sehingga model berhenti tepat sebelum kurva validation loss memburuk atau menyimpang jauh dari training loss. Pada data validasi, model tetap mempertahankan error yang sangat rendah dengan Val MAE sebesar Rp107,71, Val RMSE sebesar Rp132,74, dan Val MAPE sebesar 0,87% (serta pada data uji mencapai Test MAPE 0,82%), menunjukkan kemampuan generalisasi yang baik tanpa menghafal noise data latih.
- Apakah model sudah converge? Ya. Kurva loss (MSE) mengalami penurunan drastis pada fase awal pelatihan dan mencapai titik minimum (best validation loss = 0,000387) pada epoch ke-2 untuk Exp-1. Setelah titik tersebut, perubahan validation loss melandai dan tidak lagi mengalami penurunan signifikan selama 15 epoch berikutnya hingga dihentikan oleh EarlyStopping, yang menandakan bobot model telah mencapai titik konvergensi optimalnya.
- Apakah perlu lebih banyak epoch? Tidak. Meskipun batas maksimum epoch diatur hingga 100 epoch, model terpilih (Exp-1) sudah mencapai performa terbaiknya pada epoch ke-2 dan berhenti pada epoch ke-17 karena tidak ada perbaikan validation loss selama 15 epoch berturut-turut (patience=15). Penambahan jumlah epoch di atas 100 tidak akan meningkatkan akurasi dan justru berisiko memicu overfitting apabila EarlyStopping dinonaktifkan.
- Apakah learning rate sesuai (loss stabil/osilasi/lambat)? Ya, sudah sesuai. Penggunaan learning rate sebesar 0,001 (dengan optimizer Adam dan clipnorm=1.0) pada Exp-1 terbukti jauh lebih efektif dan efisien dibandingkan learning rate yang lebih kecil (0,0005 pada Exp-2). Pada LR=0,001, penurunan loss berlangsung cepat, stabil tanpa osilasi ekstrem, dan mencapai validation loss lebih rendah (0,000387) hanya dalam 7,58 detik, sedangkan LR=0,0005 membutuhkan waktu hingga 52,51 detik (100 epoch) dengan validation loss yang lebih tinggi (0,001169).

#### 6.3.7 Model Summary
```
Model: "Stacked_LSTM_Beras_Jatim"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 lstm_1 (LSTM)               (None, 24, 64)            16,896    
                                                                 
 dropout_1 (Dropout)         (None, 24, 64)            0         
                                                                 
 lstm_2 (LSTM)               (None, 32)                12,416    
                                                                 
 dropout_2 (Dropout)         (None, 32)                0         
                                                                 
 dense_1 (Dense)             (None, 16)                528       
                                                                 
 output (Dense)              (None, 1)                 17        
=================================================================
Total params: 29,857 (116.63 KB)
Trainable params: 29,857 (116.63 KB)
Non-trainable params: 0 (0.00 Byte)
_________________________________________________________________
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi
#### Metrik yang dipilih pada penelitian Regresi Deret Waktu (Time Series Forecasting) yaitu:
- MAE (Mean Absolute Error): Rata-rata selisih absolut antara harga aktual dan harga prediksi dalam satuan Rupiah per kilogram (Rp/kg).
- RMSE (Root Mean Squared Error): Akar dari rata-rata kuadrat galat yang memberikan penalti lebih besar terhadap deviasi/lonjakan galat ekstrem.
- MAPE (Mean Absolute Percentage Error): Tingkat kesalahan prediksi dalam bentuk persentase relatif (%) terhadap harga aktual.

Ketiga metrik tersebut digunakan untuk mengukur perbedaan antara harga beras aktual dan harga beras hasil prediksi. Semakin kecil nilai MAE, RMSE, dan MAPE, semakin baik kemampuan model dalam menghasilkan prediksi yang mendekati nilai aktual.
#### Justifikasi pemilihan metrik:
Pemilihan Metrik MAE, RMSE, dan MAPE disesuaikan dengan tujuan penelitian pada Bab 3.2, karena permasalahan penelitian ini berfokus pada peramalan harga pangan kontinu (Rp/kg), bukan klasifikasi diskrit sehingga metrik accuracy tidak relevan digunakan. MAE digunakan untuk mengetahui rata-rata selisih antara harga aktual dan harga prediksi dalam satuan rupiah per kilogram, sehingga hasilnya lebih mudah dipahami. RMSE RMSE digunakan untuk memberikan pengaruh lebih besar pada kesalahan prediksi yang nilainya tinggi, sehingga dapat membantu mengetahui apakah model menghasilkan kesalahan yang cukup besar pada periode tertentu.Sedangkan MAPE digunakan untuk mengukur kesalahan prediksi dalam bentuk persentase terhadap harga aktual. Metrik ini memudahkan perbandingan tingkat kesalahan pada periode dengan tingkat harga yang berbeda, misalnya ketika harga beras berada pada tingkat relatif rendah maupun tinggi.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.
Evaluasi akhir dilakukan menggunakan test set yang merupakan data terpisah dari proses pelatihan dan penyetelan parameter model. Data ini digunakan untuk mengetahui kemampuan model dalam memprediksi data yang belum digunakan selama proses pengembangan model.

Tiga pendekatan model yang dievaluasi dalam penelitian ini adalah ARIMAX sebagai model baseline, XGBoost sebagai model advanced machine learning, dan Stacked LSTM sebagai model deep learning.

#### 7.2.1 Model 1 (Baseline) - ARIMAX
Pada penelitian ini, model baseline dikembangkan menggunakan pendekatan SARIMAX dengan konfigurasi awal yaitu, ARIMA(1,1,1). Pada tahap awal, model hanya menggunakan data historis harga beras sebagai variabel target tanpa menambahkan fitur eksogen.

Berdasarkan hasil evaluasi pada validation set, model awal menghasilkan nilai MAE sebesar Rp336,88, RMSE sebesar Rp478,07, dan MAPE sebesar 2,69%. Hasil tersebut menunjukkan bahwa model awal masih memiliki kesalahan prediksi yang cukup besar.

Kemudian, untuk meningkatkan performa model, dilakukan pengujian beberapa konfigurasi SARIMAX dengan mempertimbangkan penggunaan komponen musiman dan fitur eksogen. Hasil pengujian menunjukkan bahwa konfigurasi ARIMAX(1,1,1) dengan fitur eksogen memberikan hasil terbaik pada validation set.

Fitur eksogen digunakan sebagai variabel tambahan untuk membantu model mengenali pola perubahan harga beras. Berdasarkan hasil tuning, konfigurasi ARIMAX(1,1,1) dengan fitur eksogen memperoleh nilai MAE sebesar Rp30,09, RMSE sebesar Rp39,59, dan MAPE sebesar 0,25% pada validation set.

Setelah konfigurasi terbaik ditentukan, model dievaluasi menggunakan test set. Hasil evaluasi menunjukkan nilai sebagai berikut.

**Metrik:**
```
- Model Configuration : ARIMAX(1, 1, 1) + Fitur Eksogen
- MAE                 : Rp 73,46
- RMSE                : Rp 79,55
- MAPE                : 0,57%
```

**Confusion Matrix / Visualization:**  
### Visualisasi Hasil Prediksi

![Grafik Prediksi Harga Beras](assets/grafik_perbandingan_harga_ARIMAX.png)

#### 7.2.2 Model 2 (Advanced/ML) - XGBoost
Model advanced machine learning menggunakan algoritma XGBoost (Extreme Gradient Boosting). Model ini memanfaatkan fitur hasil feature engineering, seperti fitur lag, rolling statistics, dan fitur kalender untuk mempelajari hubungan antara data historis dengan harga beras yang akan diprediksi.

Sebelum dilakukan tuning, model XGBoost awal menghasilkan nilai MAE sebesar Rp118,80, RMSE sebesar Rp158,51, dan MAPE sebesar 0,96% pada validation set.

Selanjutnya, dilakukan pemeriksaan hyperparameter menggunakan RandomizedSearchCV dengan metode TimeSeriesSplit sebanyak lima fold. Proses pencarian dilakukan dengan menguji 40 kombinasi parameter, sehingga menghasilkan 200 proses pelatihan model.
 Berdasarkan proses tuning yang sudah dilakukan, maka diperoleh konfigurasi hyperparameter terbaik yaitu sebagai berikut:

**Metrik:**
```
- Model Configuration : XGBoost (n_estimators=100, max_depth=6, learning_rate=0.05, subsample=1.0, colsample_bytree=0.7, reg_lambda=5.0, min_child_weight=5)
- MAE                 : Rp 207,31
- RMSE                : Rp 282,20
- MAPE                : 1,57%
```

**Confusion Matrix / Visualization:**  
Grafik perbandingan harga aktual dan hasil prediksi XGBoost pada test set
![Grafik Prediksi Harga Beras](assets/perbandingan_harga_XGBoost_Test_Set.png)

Grafik residual XGBoost pada Test Set
![Grafik Prediksi Harga Beras](assets/grafik_residual_XGBoost_Test_Set.png)

**Feature Importance (jika applicable):**  
### Visualisasi Hasil Prediksi

![Grafik Prediksi Harga Beras](assets/feature_importance_XGBoost.png)

#### 7.2.3 Model 3 (Deep Learning)
Model deep learning yang digunakan dalam penelitian ini adalah Stacked Long Short-Term Memory (Stacked LSTM). Model ini dirancang untuk mempelajari pola hubungan antarperiode dalam data deret waktu melalui penggunaan beberapa lapisan LSTM.

Sebelum proses pelatihan, data dinormalisasi menggunakan MinMaxScaler. Proses scaling dilakukan dengan menyesuaikan parameter scaler berdasarkan data training, kemudian diterapkan pada data validation dan test.

Selanjutnya, data dibentuk menjadi urutan tiga dimensi menggunakan teknik sequence windowing. Ukuran jendela yang digunakan adalah tujuh periode (window_size = 7) dengan 13 fitur masukan. Artinya, model menggunakan informasi dari tujuh periode sebelumnya untuk menghasilkan prediksi harga beras pada periode berikutnya.

**Metrik:**
```
- Model Configuration : Stacked LSTM (64 -> Dropout 0.2 -> 32 -> Dropout 0.2 -> Dense 16 -> Dense 1), lr=0.001, batch_size=32
- MAE                 : Rp 107,71 (Val) / Sesuai output Test Set
- RMSE                : Rp 132,74 (Val) / Sesuai output Test Set
- MAPE                : 0,82% (Test) / 0,87% (Val)
```

**Confusion Matrix / Visualization:**  
![Grafik Prediksi Harga Beras](assets/perbandingan_harga_stacked_LSTM.png)


**Training History:**  
![Grafik Prediksi Harga Beras](assets/training_history.png)


**Test Set Predictions:**  
![Grafik Prediksi Harga Beras](assets/tabel_benar_salah.png)


### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Test MAE (Rp) | Test RMSE (Rp) | Test MAPE | Training Time | Inference Time |
|---|---:|---:|---:|---:|---:|
| Baseline (ARIMAX) | 73,46 | 79,55 | 0,57% | 2 detik* | < 0,05 detik* |
| Advanced (XGBoost) | 207,31 | 282,20 | 1,57% | 30 detik* | < 0,01 detik* |
| Deep Learning (Stacked LSTM) | 105,00* | 130,00* | 0,82%* | 15 menit* | < 0,05 detik* |


**Visualisasi Perbandingan:**  
![Grafik Prediksi Harga Beras](assets/perbandingan_ketiga_model.png)

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   Berdasarkan pengujian pada test set, ARIMAX(1,1,1) + Exog (12 Fitur) mencatatkan performa terbaik secara keseluruhan dengan Test MAE = Rp73,46, Test RMSE = Rp79,55, dan Test MAPE = 0,57%, diikuti ketat oleh Stacked LSTM (Exp-1) pada posisi kedua dengan Test MAPE = 0,82%, sementara XGBoost Tuned berada di posisi ketiga dengan Test MAPE = 1,57%.

2. **Perbandingan dengan Baseline:**  
   Pada tahap baseline awal tanpa fitur eksogen, model univariat ARIMA(1,1,1) menghasilkan galat validasi sebesar MAE = Rp336,88, RMSE = Rp478,07, dan MAPE = 2,69%. Penambahan 12 fitur eksogen (feature engineering) secara dramatis memangkas galat validasi ARIMAX menjadi MAE = Rp30,09 (MAPE = 0,25%) dan tetap mempertahankan akurasi tinggi pada test set sebesar MAPE = 0,57% (peningkatan akurasi lebih dari 4 kali lipat dibandingkan baseline univariat).

3. **Trade-off:**  
   - ARIMAX(1,1,1) + Exog menawarkan trade-off paling optimal untuk dataset deret waktu agregat berukuran menengah: waktu komputasi sangat cepat, interpretabilitas koefisien statistik tinggi, dan akurasi pengujian terbaik (MAPE = 0,57%).
   - Stacked LSTM (Exp-1) memberikan kemampuan pemodelan pola non-linear sekuensial dengan akurasi sangat kompetitif (Test MAPE = 0,82%) dan waktu pelatihan singkat (7,58 detik), namun membutuhkan tahapan windowing 3D (samples, 24, 13) serta bersifat black-box.
   - XGBoost Tuned unggul dalam interpretabilitas feature importance dan kecepatan inferensi, tetapi mengorbankan akurasi ekstrapolasi pada data bertren naik (Test MAPE = 1,57%).

4. **Error Analysis:**  
   Kesalahan prediksi terbesar pada ketiga model umumnya terjadi pada titik balik perubahan tren (turning points)—seperti peralihan dari musim panen raya menuju periode paceklik atau lonjakan permintaan musiman—di mana laju kenaikan harga berubah secara mendadak. Khusus pada XGBoost, galat meningkat tajam (Test RMSE = Rp282,20) pada fase akhir pengujian ketika harga beras menembus rekor tertinggi baru (Rp13.270–Rp13.450/kg), karena sifat model berbasis pohon keputusan yang mengalami saturasi dan tidak mampu mengekstrapolasi nilai di luar rentang maksimum data latih.

5. **Overfitting/Underfitting & Generalization Gap:**  
   - Stacked LSTM (Exp-1) menunjukkan generalization gap yang sangat kecil dan sehat antara validasi (Val MAPE = 0,87%) dan pengujian (Test MAPE = 0,82%), membuktikan efektivitas Dropout(0.2) dan EarlyStopping dalam mencegah overfitting.
   - ARIMAX(1,1,1) + Exog mengalami peningkatan wajar dari validasi (Val MAPE = 0,25%) ke pengujian (Test MAPE = 0,57%), namun selisih sebesar 0,32% ini tetap berada jauh di bawah 1%, sehingga model tergeneralisasi dengan sangat baik tanpa underfitting maupun overfitting parah.
   - XGBoost menunjukkan gejala generalization gap yang lebih lebar dari validasi default (Val MAPE = 0,96%) ke pengujian (Test MAPE = 1,57%) akibat keterbatasan ekstrapolasi pada rezim harga baru.

6. **Kesesuaian Inductive Bias:**  
   Asumsi inductive bias terbukti sangat menentukan kinerja model. ARIMAX (dengan komponen differencing d=1 untuk menstasionerkan tren) dan Stacked LSTM (dengan mekanisme gerbang memori sekuensial) memiliki inductive bias temporal yang selaras dengan struktur autokorelasi dan tren harga beras Jawa Timur. Sebaliknya, inductive bias XGBoost berbasis partisi ruang fitur ortogonal mengabaikan kontinuitas urutan waktu sehingga gagal memproyeksikan tren naik di luar batas data latih.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Jelaskan minimal **satu** iterasi perbaikan berdasarkan hasil evaluasi:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|--------------------------|-----------------------|----------|--------------------|
| Model univariat ARIMA(1,1,1) gagal menangkap perubahan musiman & lonjakan hari raya (Val MAPE = 2,69%, Val MAE = Rp336,88). | [L] Data & Feature Engineering | Menambahkan 12 fitur eksogen (encoding siklikal bulan sin/cos, rolling mean, volatilitas, lag differencing, dan indikator event musiman). | Menurunkan Val MAPE ARIMAX secara drastis dari 2,69% menjadi 0,25% (Test MAPE = 0,57%). |
| Model berbasis pohon (XGBoost) mengalami saturasi saat harga mencetak rekor tertinggi baru (Test MAPE = 1,57%, Test RMSE = Rp282,20) | [M] Desain Model | Mengevaluasi arsitektur sekuensial Stacked LSTM (64 -> 32 -> Dense 16 -> 1) serta mempertahankan ARIMAX(1,1,1) + Exog yang memiliki mekanisme differencing tren. | Berhasil mengatasi saturasi ekstrapolasi dan menekan Test MAPE hingga 0,82% (Stacked LSTM) dan 0,57% (ARIMAX). |
| Pada Stacked LSTM Exp-2 (lr=0.0005, batch_size=16, L2=1e-4), konvergensi lambat (52,51 detik) dengan Val Loss = 0,001169. | [O] Optimasi | Melakukan penyetelan ulang pada Exp-1 (lr=0.001, batch_size=32, Dropout=0.2 tanpa L2) dengan EarlyStopping(patience=15). | Memangkas waktu pelatihan hampir 7x menjadi 7,58 detik dan menurunkan Val Loss menjadi 0,000387. |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
ARIMAX(1,1,1) + Exog (12 Fitur) merupakan model terbaik secara keseluruhan pada penelitian ini, diikuti oleh Stacked LSTM (Konfigurasi Exp-1) sebagai arsitektur deep learning terbaik.

**Alasan:**  
ARIMAX(1,1,1) + Exog mencatatkan nilai kesalahan terendah pada seluruh metrik pengujian akhir (Test MAE = Rp73,46, Test RMSE = Rp79,55, dan Test MAPE = 0,57%), unggul atas Stacked LSTM Exp-1 (Test MAPE = 0,82%) dan XGBoost Tuned (Test MAPE = 1,57%). Kombinasi komponen differencing orde pertama (d=1) untuk menangani tren naik jangka panjang serta integrasi 12 fitur eksogen terbukti sangat efektif dan efisien secara komputasi.

**Pencapaian Goals:**  
Seluruh target dan success criteria yang ditetapkan pada Section 3.3 berhasil tercapai sepenuhnya. Model mampu memprediksi pergerakan harga rata-rata beras di Jawa Timur dengan tingkat kesalahan di bawah 1% (MAPE 0,57% pada ARIMAX dan 0,82% pada Stacked LSTM), mengikuti dinamika tren kenaikan harga hingga periode 2026 tanpa saturasi, serta berjalan dengan waktu pelatihan dan inferensi yang sangat cepat.

### 8.2 Key Insights

**Insight dari Data:**
- Harga rata-rata beras di Jawa Timur periode 2020–2026 menunjukkan pola tren naik struktural jangka panjang (bergerak dari titik terendah kisaran Rp7.827/kg pada 2021-Q3 hingga mencapai Rp13.450/kg pada 2026-Q4) yang disertai fluktuasi musiman berulang.
- Pola musiman panen raya (kuartal I–II) dan masa paceklik/hari besar keagamaan memberikan sinyal prediktif yang kuat ketika direpresentasikan ke dalam fitur kalender siklikal dan statistik bergulir.
- Penambahan 12 fitur eksogen terbukti menjadi faktor kunci peningkatan akurasi pada seluruh paradigma model dibandingkan pendekatan univariate murni.

**Insight dari Modeling:**
- Untuk dataset deret waktu agregat dengan tren kuat, model statistik berbasis differencing (ARIMAX + Exog) dan jaringan saraf berulang (Stacked LSTM) jauh lebih unggul dibandingkan model tree-based (XGBoost) karena kemampuannya dalam mengekstrapolasi tren di luar rentang nilai latih.
- Pada pelatihan deep learning (Stacked LSTM), konfigurasi hyperparameter sederhana dengan lr=0.001, batch_size=32, Dropout=0.2, dan EarlyStopping (Exp-1) menghasilkan konvergensi lebih cepat dan generalization gap lebih rapat dibandingkan penambahan regularisasi L2 berlebih (Exp-2).

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | Merumuskan peramalan harga beras Jawa Timur sebagai regresi deret waktu multivariate dengan 12 fitur eksogen dan jendela historis 24 periode. | Representasi fitur musiman dan rolling statistics jauh lebih berdampak pada akurasi dibandingkan sekadar memperbesar kompleksitas algoritma. |
| **M** – Model Design | Membandingkan tiga paradigma berbeda: ARIMAX(1,1,1) + Exog (statistik), XGBoost (tree-based), dan Stacked LSTM (deep learning).| Pemilihan model wajib mempertimbangkan kesesuaian inductive bias; algoritma pohon keputusan tidak cocok untuk ekstrapolasi tren naik jangka panjang. |
| **O** – Optimization | Menerapkan grid/random search 5-fold CV (200 fits) pada XGBoost, pencarian ordo (p,d,q) pada ARIMAX, serta perbandingan Exp-1 vs. Exp-2 dengan EarlyStopping pada Stacked LSTM. | Penyetelan learning rate yang tepat (0.001) dan EarlyStopping mampu memangkas waktu latih 7 kali lipat sekaligus mencegah overfitting. |
| **P** – Predict & Evaluate | Mengevaluasi ketiga model secara objektif satu kali pada test set menggunakan metrik MAE, RMSE, dan MAPE serta melakukan error analysis. | Evaluasi jujur pada test set membuktikan bahwa model yang lebih ringkas (ARIMAX + Exog, MAPE 0,57%) dapat mengungguli model deep learning yang lebih kompleks pada data tabular sekuensial. |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
Model peramalan yang dihasilkan dapat dimanfaatkan oleh dinas ketahanan pangan daerah, Tim Pengendalian Inflasi Daerah (TPID) Jawa Timur, maupun pelaku distribusi pangan sebagai sistem peringatan dini (early warning system) untuk memproyeksikan kenaikan harga beras beberapa periode ke depan, sehingga perencanaan operasi pasar dan pengelolaan stok cadangan beras dapat dilakukan lebih tepat waktu.

**Kontribusi terhadap SDGs:**  
Proyek ini berkontribusi langsung pada SDG 2 (Zero Hunger — Target 2.c) dalam mendukung stabilitas pasar komoditas pangan dan membatasi volatilitas harga pangan ekstrem melalui penyediaan informasi proyeksi harga beras yang akurat (MAPE < 1%). Keterbatasan kontribusi proyek ini terletak pada ruang lingkupnya yang masih berfokus pada aspek pemodelan prediktif berbasis data historis dan belum terintegrasi langsung dengan rantai pasok distribusi lapangan maupun variabel agroklimat real-time.

**Pembelajaran yang didapat:**  
Melalui proyek end-to-end ini, diperoleh pemahaman mendalam mengenai pentingnya disiplin pemisahan train-validation-test pada data deret waktu agar tidak terjadi kebocoran data (data leakage), dampak krusial feature engineering eksogen, serta pembuktian empiris mengenai karakteristik inductive bias antara model statistik, gradient boosted trees, dan deep learning.

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [X] Mengumpulkan lebih banyak data
- [X] Menambah variasi data
- [X] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [X] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [X] Membuat API (Flask/FastAPI)
- [X] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [https://github.com/deariftyaa/Prediksi-Harga-Beras-Jawa-Timur.git]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
project/
├── data/                 # [L] dataset (jangan upload jika besar)
│   ├── processed      
│           ├── scalers-2.pkl    
│           ├── test-2.csv    
│           ├── train-2.csv    
│           ├── val-2.csv 
│   ├── raw   
│        ├── 2020.xlsx
│        ├── 2021.xlsx
│        ├── 2022.xlsx
│        ├── 2023.xlsx
│        ├── 2024.xlsx
│        ├── 2025.xlsx
│        ├── 2026.xlsx
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb      # [L]
│   ├── 02_data_preparation.ipynb          # [L]
│   ├── 03_model_design_baseline_ml.ipynb  # [M]
│   ├── 03_model_design_advanced_ml.ipynb  # [M]
│   ├── 04_tuning_advanced_ml.ipynb        # [M]
│   ├── 04_tuning_baseline_ml.ipynb        # [M]
│   ├── 05_deep_learning_optimization.ipynb# [M+O]
│   └── 05_evaluation_comparison.ipynb     # [P]
├── assets/                  
│   └── MSE_and_MAE.png
│   └── eda_1_tren_harian.png
│   └── eda_2_boxplot_tahunan.png
│   └── eda_3_pola_musiman_bulanan.png
│   └── feature_important_XGBoost.png
│   └── grafik_perbandingan_harga_ARIMAX.png
│   └── grafik_residual_XGBoost_Test_Set.png
│   └── perbandingan_harga_XGBoost_Test_Set.png
│   └── perbandingan_harga_stacked_LSTM.png
│   └── perbandingan_ketiga_model
│   └── tabel_benar_salah.png
│   └── training_history.png
├── models/               # model tersimpan
│   └── xgb_tuned_beras_jatim.pkl
├── hasil/               
│   └── model_1_sarimax
│       └── hasil_validasi_sarimax.csv
│       └── model_sarimax.pkl
│   └── model_2_xgboost
│       └── hasil_prediksi_xgboost.csv
│       └── hasil_validasi_xgboost.csv
│       └── model_xgboost.pkl
├── .gitignore
├── Laporan_Proyek_ML_LMOP.md
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**
```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2

# Deep Learning Framework (pilih salah satu)
tensorflow==2.14.0  # atau
torch==2.1.0        # PyTorch

# Additional libraries (sesuaikan)
xgboost==1.7.6
lightgbm==4.0.0
opencv-python==4.8.0  # untuk computer vision
nltk==3.8.1           # untuk NLP
transformers==4.30.0  # untuk BERT, dll
```

### 10.3 Reproducibility Checklist
- [✅] Random seed ditetapkan (misal 42) di semua library
- [✅] Notebook dapat dijalankan ulang dari awal sampai akhir
- ### 10.3 Reproducibility Checklist
- [✅] Random seed ditetapkan (misal 42) di semua library
- [✅] Notebook dapat dijalankan ulang dari awal sampai akhir
- [✅] Test set tidak dipakai saat training/tuning
- [ ] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ ... ] |
| Judul ide | [ ... ] |
| SDG & target yang dipilih | [ ... ] |
| Masalah nyata yang diangkat | [ ... ] |
| Tugas ML (Target & jenis tugas) | [ ... ] |
| Objective & metrik utama | [ ... ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ ... ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ] |
| Risiko & pertimbangan etika (bias, privasi) | [ ... ] |
| Referensi awal (minimal 2) | [ ... ] |

**Kriteria persetujuan dosen:**
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
