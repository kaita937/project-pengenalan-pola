# Naskah Presentasi Proyek Pengenalan Pola
**Judul:** Sistem Pengenalan Pola Deteksi Kesalahan Bacaan Tajwid Surah Al-Ikhlas Menggunakan Ekstraksi Fitur Multi-Domain dan Klasifikasi Hierarkis 2-Tahap  
**Estimasi Durasi:** 10–12 Menit Presentasi Materi + 3 Menit *Live Demo* Aplikasi Streamlit

---

## Panduan Persiapan Sebelum Maju Presentasi
1. Jalankan aplikasi Streamlit terlebih dahulu sebelum giliran maju agar sudah siap di tab browser:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app/streamlit_app.py
   ```
2. Gunakan 6 gambar siap pakai di folder `reports/figures/` untuk ditempel langsung ke slide PPT/Canva Anda (setiap slide di bawah sudah mencantumkan nama file gambarnya).

---

## SLIDE 1 — Pembukaan & Latar Belakang Masalah (± 1 Menit)
* **Visual di Slide:** Judul proyek, nama/NIM, ilustrasi gelombang suara bacaan Al-Qur'an, dan teks Arab Surah Al-Ikhlas Ayat 1–4.
* **Naskah Bicara:**
  > "Assalamu’alaikum warahmatullahi wabarakatuh. Selamat pagi/siang Bapak Dosen dan teman-teman sekalian.  
  > Pada kesempatan ini, saya akan mempresentasikan proyek implementasi mata kuliah **Pengenalan Pola** dengan topik: **Sistem Deteksi Kesalahan Bacaan Tajwid pada Surah Al-Ikhlas Menggunakan Ekstraksi Fitur Audio Multi-Domain dan Klasifikasi Hierarkis Dua Tahap**.  
  >
  > Mengapa topik ini saya angkat? Saat seseorang belajar membaca Al-Qur'an secara mandiri, kesalahan tajwid yang sifatnya halus—seperti kurangnya pantulan **Qalqalah** di ujung ayat atau tertukarnya harakat **Dhammah menjadi sukun**—sering kali tidak disadari tanpa kehadiran pengajar. Secara ilmiah, setiap hukum tajwid ternyata memiliki **pola fisik akustik dan spektral yang sangat khas**, sehingga sangat ideal dipecahkan menggunakan pendekatan *Statistical Pattern Recognition* yang kita pelajari di kelas."

---

## SLIDE 2 — Dataset & Tantangan Pengenalan Pola (± 1 Menit)
* **Visual di Slide:** Tabel ringkasan dataset Hugging Face `MuazAhmad7/Surah_Ikhlas-Labeled_Dataset` (1.506 file `.wav`, 384 partisipan, Ayat 1–4; 655 *Correct* vs 851 *Error*) dan diagram 4 kategori kesalahan.
* **Naskah Bicara:**
  > "Dataset yang digunakan adalah dataset publik Surah Al-Ikhlas berlabel dari Hugging Face yang terdiri dari **1.506 rekaman audio WAV** yang dibacakan oleh **384 partisipan berbeda** untuk Ayat 1 sampai Ayat 4.  
  > Dari 1.506 sampel tersebut, terdapat **655 bacaan benar (*Correct*)** dan **851 bacaan salah (*Error*)**.  
  >
  > Setelah saya bedah metadata anotasi kesalahannya, terdapat **4 pola kesalahan utama**:  
  > 1. Kesalahan **Qalqalah Kubra huruf Dal** di akhir ayat seperti *Ahad*, *Ash-Shamad*, dan *Yuulad* (431 sampel),  
  > 2. Kesalahan **Qalqalah Sughra pada kata *Yalid* atau Qalqalah ganda** di Ayat 3 (202 sampel),  
  > 3. Kesalahan **harakat Dhammah huruf Fa pada kata *Kufuwan*** di Ayat 4 yang sering terbaca sukun menjadi *'kufwan'* (174 sampel), serta  
  > 4. Kesalahan **makhraj huruf dan sukun lainnya** (44 sampel).  
  >
  > Tantangan kritis pada dataset ini adalah setiap partisipan merekam hingga 4 ayat. Oleh karena itu, seluruh pengujian pada proyek ini menggunakan **5-Fold StratifiedGroupKFold berdasarkan ID Partisipan**, sehingga dijamin **0% kebocoran suara pembicara (*zero speaker leakage*)** antara data latih dan data uji."

---

## SLIDE 3 — Arsitektur Sistem Hierarkis 2-Tahap (± 1,5 Menit)
* **Visual di Slide:** Diagram alur *Training Mode vs Classification Mode* (`Audio -> Preprocessing -> Multi-Domain Features -> Tahap 1 (Benar/Salah) -> Tahap 2 (Diagnosa 4 Kategori Error)`).
* **Naskah Bicara:**
  > "Mengacu pada materi kuliah mengenai dua proses utama sistem Pengenalan Pola, arsitektur ini memisahkan secara tegas **Training Mode** dan **Classification Mode**.  
  >
  > Sistem dirancang secara **hierarkis dalam 2 tahap**:  
  > - **Tahap Pertama** berfungsi sebagai verifikator biner: menentukan apakah bacaan ayat tersebut **Benar sesuai tajwid** atau **Mengandung kesalahan**.  
  > - Apabila Tahap Pertama mendeteksi kesalahan, vektor fitur diteruskan ke **Tahap Kedua**, yaitu pengklasifikasi multi-kelas yang mendiagnosa **jenis kesalahan spesifiknya** sekaligus memberikan rekomendasi cara memperbaiki artikulasinya."

---

## SLIDE 4 — Pra-pemrosesan Audio & Isolasi Sinyal Aktif (± 1 Menit)
* **Visual di Slide:** Gambar `reports/figures/01_waveform_spectrogram_comparison.png`.
* **Naskah Bicara:**
  > "Sebelum mengekstrak fitur, sinyal suara melewati 4 langkah *preprocessing*: konversi ke **mono 16 kHz**, pemotongan keheningan di awal dan akhir rekaman (**Silence Trimming** pada ambang 25 dB), **normalisasi amplitudo** ke rentang `[-1, 1]`, serta filter **Pre-emphasis (0,97)** untuk mempertegas frekuensi tinggi konsonan hijaiyah.  
  >
  > Pada grafik perbandingan di slide ini terlihat jelas perbedaan pola fisiknya: pada bacaan **Correct** di sebelah kiri, di area kotak kuning **25% akhir sinyal (Tail ROI)** terdapat jeda tahanan singkat huruf Dal sukun yang diikuti **ledakan energi pantulan Qalqalah**, sedangkan pada bacaan **Error** di sebelah kanan, energi sinyal langsung habis tanpa pantulan."

---

## SLIDE 5 — Inovasi Ekstraksi Fitur Multi-Domain (± 2 Menit)
* **Visual di Slide:** Ilustrasi 3 kelompok fitur (Total **377 fitur**: Global 1D [268] + Lokal ROI Tajwid [76] + Citra 2D Mel-Spectrogram GLCM [29] + Indikator Ayat [4]).
* **Naskah Bicara:**
  > "Di sinilah inti penerapan materi ekstraksi fitur kita. Jika kita hanya mengambil rata-rata MFCC secara **global** dari awal sampai akhir ayat yang berdurasi 3–4 detik, maka sinyal pantulan Qalqalah yang hanya berdurasi **0,25 detik di ujung ayat** akan tenggelam terata-rata oleh kata-kata sebelumnya.  
  >
  > Karena itu, saya menggabungkan konsep **Global Features, Local/Regional Features, dan Image Texture Features** dari materi kuliah menjadi 3 kelompok fitur:  
  > 1. **Kelompok A — Fitur Akustik Global 1D (268 fitur):** Meliputi 20 koefisien MFCC, Delta dan Delta-Delta MFCC, *Zero-Crossing Rate*, *RMS Energy*, serta fitur spektral yang diringkas memakai **Statistik Histogram Orde-1** sesuai materi kuliah: *Mean, Standard Deviation, Skewness, Kurtosis,* dan *Shannon Entropy*.  
  > 2. **Kelompok B — Fitur Lokal / *Region-of-Interest* Tajwid (76 fitur):** Sinyal dibagi menjadi 3 segmen waktu—**Awal (0–35%)**, **Tengah (35–75%)** untuk menangkap *Yalid* dan *Kufuwan*, serta **Akhir / Tail ROI (75–100%)** khusus untuk menangkap rasio lonjakan energi dan puncak pantulan Qalqalah Kubra.  
  > 3. **Kelompok C — Fitur Tekstur Citra Mel-Spectrogram Orde-2 (29 fitur):** Sinyal suara diubah menjadi citra **Mel-Spectrogram**, dikuantisasi ke **32 derajat keabuan**, lalu diekstrak matriks ketetanggaan piksel **GLCM (*Gray-Level Co-occurrence Matrix*)**—meliputi *Contrast, Dissimilarity, Homogeneity, Energy,* dan *Correlation* baik pada spektrogram penuh maupun potongan *Tail Patch*."

---

## SLIDE 6 — Hasil Studi Ablasi Fitur (± 1 Menit)
* **Visual di Slide:** Gambar `reports/figures/02_feature_ablation.png` dan daftar 5 fitur paling penting dari `reports/top_features.csv`.
* **Naskah Bicara:**
  > "Apakah penggabungan 3 domain fitur ini benar-benar berdampak? Saya membuktikannya lewat **Studi Ablasi Fitur** menggunakan validasi silang 5-fold.  
  > - Fitur Global 1D saja menghasilkan akurasi **79,35%** dengan ROC-AUC **0,8463**.  
  > - Menariknya, hanya dengan **76 fitur Lokal ROI Tajwid**, skor ROC-AUC justru lebih tinggi yaitu **0,8596**—membuktikan bahwa fokus pada zona lokasi tajwid sangat efektif.  
  > - Fitur tekstur citra GLCM saja dengan 29 fitur sudah mampu mencapai akurasi **73,97%**.  
  > - Dan ketika ketiganya digabungkan menjadi **377 fitur multi-domain**, performa meningkat signifikan ke posisi tertinggi: **Akurasi 81,27%, F1-Macro 0,8066, dan ROC-AUC 0,8738**. Bahkan pada analisis *Feature Importance*, fitur tekstur GLCM dan MFCC pada zona *Tail ROI* masuk ke jajaran fitur paling diskriminatif."

---

## SLIDE 7 — Reduksi Dimensi (PCA, Fisher LDA) & *Curse of Dimensionality* (± 1,5 Menit)
* **Visual di Slide:** Gambar `reports/figures/03_curse_of_dimensionality.png` dan `reports/figures/04_pca_lda_feature_space.png`.
* **Naskah Bicara:**
  > "Selanjutnya saya menguji fenomena **Curse of Dimensionality** serta metode reduksi dimensi dari materi kuliah, yaitu **SelectKBest, PCA, dan Fisher's Linear Discriminant (LDA)**.  
  >
  > Pada grafik kiri, ketika diuji menggunakan pengklasifikasi berbasis jarak seperti **k-Nearest Neighbors (kNN)**, terlihat kurva berbentuk huruf U yang persis seperti teori di slide kuliah: *error rate* pada pembicara baru turun dari **30,5%** (saat 5 fitur) ke titik optimal **22,58%** pada **150 fitur**, namun ketika fitur terus ditambah hingga 377, *error*-nya justru **naik kembali ke 23,64%** akibat kutukan dimensi.  
  >
  > Sebaliknya, dengan **PCA (95% variansi)** kita bisa memadatkan ruang fitur sambil menjaga akurasi di **80,08%**, dan pada plot **Fisher LDA** di sebelah kanan terlihat pemisahan distribusi yang tegas baik antara bacaan *Correct* vs *Error* pada Tahap 1 maupun pengelompokan 4 kategori kesalahan pada Tahap 2."

---

## SLIDE 8 — Komparasi 5 Pengklasifikasi Tahap 1 & Tahap 2 (± 1,5 Menit)
* **Visual di Slide:** Gambar `reports/figures/05_classifier_comparison.png` dan `reports/figures/06_confusion_matrices.png`.
* **Naskah Bicara:**
  > "Pada tahap klasifikasi, saya membandingkan 5 algoritma: **kNN, SVM Linear, SVM RBF, Random Forest, dan Multi-Layer Perceptron (Neural Network)**, sekaligus membandingkan skema **Unified (1 model gabungan seluruh ayat)** melawan **Per-Verse Specialist (4 model terpisah per ayat)**.  
  >
  > Hasilnya:  
  > - Pada **Tahap 1**, pemenangnya adalah **Unified SVM dengan kernel RBF**, mencapai **Akurasi 81,27%, Balanced Accuracy 80,32%, F1-Macro 0,8066, dan ROC-AUC 0,8738** pada pembicara yang belum pernah dilihat sebelumnya. Model *Unified* mengungguli model terpisah karena SVM RBF mendapat manfaat dari jumlah sampel latih lintas ayat yang 4 kali lebih banyak untuk mempelajari pola akustik Qalqalah Dal yang serupa di keempat ayat. Untuk evaluasi spesifik per ayat, akurasi tertinggi dicapai pada **Ayat 4 sebesar 85,71% (ROC-AUC 0,9013)**.  
  > - Pada **Tahap 2** untuk mendiagnosa 4 kategori kesalahan spesifik, pemenangnya adalah **Random Forest** dengan **Akurasi 84,72%** dan **Balanced Accuracy 68,36%**."

---

## SLIDE 9 — *Live Demo* Aplikasi Web Interaktif Streamlit (± 2–3 Menit)
* **Visual:** Beralih ke layar browser aplikasi Streamlit (`http://localhost:8501`).
* **Urutan Klik & Narasi Saat Demo:**
  1. **Tunjukkan Sidebar & Pilih Ayat 1 atau Ayat 4:**
     > "Sekarang saya tunjukkan implementasi *Classification Mode*-nya pada aplikasi web Streamlit. Di panel kiri kita bisa memilih Ayat 1 sampai 4 lengkap dengan teks Arab, fokus hukum tajwid, dan pemutar audio referensi bacaan yang benar maupun salah dari dataset."
  2. **Demo Sampel Benar vs Sampel Salah (`Uji Bacaan 2-Tahap`):**
     > "Pertama, kita uji sampel dataset berlabel *Correct*—sistem memverifikasi pada Tahap 1 bahwa bacaan **Benar (Sesuai Tajwid)** beserta skor keyakinannya, dan memplot posisi rekaman (ikon pin oranye) tepat di gugus hijau pada ruang fitur 2D PCA.  
     > Kedua, kita pilih sampel berlabel *Error* pada Ayat 4—Tahap 1 langsung mendeteksi kesalahan, dan Tahap 2 otomatis mendiagnosa jenis kesalahannya (misalnya kesalahan harakat Dhammah *Kufuwan* / Qalqalah Dal) lengkap dengan saran perbaikan artikulasi."
  3. **Demo Rekam Suara Langsung (`Rekam Mikrofon`):**
     > "Kita juga bisa menguji secara *real-time* menggunakan mikrofon laptop. Saya coba rekam bacaan Ayat 1..." *(rekam 1x dengan Qalqalah Dal jelas, atau sengaja tahan Dal tanpa pantulan untuk menunjukkan sistem mendeteksi error Qalqalah Akhir)*.
  4. **Klik Tab `Bedah Pola Sinyal` (15 detik):**
     > "Di tab *Bedah Pola Sinyal*, seluruh proses *white-box* Pengenalan Pola ditampilkan transparan: mulai dari durasi *trimmed*, batas *Tail ROI*, gambar *Mel-Spectrogram*, *heatmap MFCC*, hingga tabel nilai vektor fiturnya."

---

## SLIDE 10 — Kesimpulan (± 30 Detik)
* **Visual di Slide:** 3 poin kesimpulan utama & ucapan terima kasih.
* **Naskah Bicara:**
  > "Sebagai penutup, ada tiga kesimpulan utama dari proyek ini:  
  > 1. Kombinasi fitur **Global Akustik 1D, Lokal ROI Tajwid, dan Tekstur Citra GLCM Mel-Spectrogram (377 fitur)** terbukti saling melengkapi dan meningkatkan akurasi dibanding fitur domain tunggal.  
  > 2. Eksperimen membuktikan secara empiris fenomena **Curse of Dimensionality** pada kNN serta efektivitas proyeksi **PCA dan Fisher LDA**.  
  > 3. Arsitektur **Hierarkis 2-Tahap** mencapai akurasi **81,27% (ROC-AUC 0,8738)** pada verifikasi tajwid bebas kebocoran pembicara dan **84,72%** pada diagnosa kategori kesalahan spesifik.  
  >
  > Sekian presentasi dari saya, terima kasih. Wassalamu’alaikum warahmatullahi wabarakatuh."

---

## Lampiran: Antisipasi Pertanyaan Dosen (Q&A Cheat Sheet)

1. **"Kenapa tidak langsung pakai Deep Learning end-to-end seperti CNN besar atau Whisper/Wav2Vec2?"**
   * **Jawaban:** Dalam mata kuliah Pengenalan Pola, tujuan utamanya adalah memahami dan membuktikan bagaimana **representasi fitur (*feature engineering*)** bekerja secara *white-box* dan dapat dijelaskan secara fisis. Dengan menggabungkan *Tail ROI* dan *GLCM Mel-Spectrogram*, kita bisa menjelaskan secara eksak *mengapa* suatu bacaan dinilai salah (misalnya rasio energi pantulan di 25% akhir ayat rendah), serta tetap kompetitif pada ukuran data menengah (1.506 sampel) tanpa membutuhkan GPU besar.

2. **"Bagaimana kamu memastikan akurasi 81,27% itu bukan karena model menghafal suara orangnya?"**
   * **Jawaban:** Setiap file memiliki kode `ID{partisipan}` (total 384 orang). Saya menggunakan `StratifiedGroupKFold` dengan `groups=participant_id`, dan memverifikasinya lewat *automated unit test* (`pytest`) bahwa irisan partisipan antara *train* dan *test* di setiap *fold* adalah nol. Jadi model 100% diuji pada suara orang baru.

3. **"GLCM kan materi ekstraksi fitur citra (gambar), kenapa bisa dipakai di proyek suara dan malah jadi salah satu fitur terpenting?"**
   * **Jawaban:** Ketika sinyal audio ditransformasikan lewat *Short-Time Fourier Transform* ke skala Mel menjadi **Mel-Spectrogram**, sinyal suara berubah menjadi matriks 2 dimensi (waktu vs frekuensi) yang identik dengan citra *grayscale*. Pantulan Qalqalah membentuk pola garis vertikal kontras tajam di ujung spektrogram, sedangkan bacaan vokal/dengung membentuk tekstur horizontal halus—pola spasial 2D inilah yang ditangkap sangat baik oleh statistik ketetanggaan piksel orde-2 pada GLCM (*energy, homogeneity, contrast*).

4. **"Kenapa pada SVM RBF model *Unified* (1 model semua ayat) lebih bagus daripada *Per-Verse Specialist* (4 model per ayat)?"**
   * **Jawaban:** Karena keempat ayat Surah Al-Ikhlas sama-sama diakhiri oleh hukum **Qalqalah Kubra pada huruf Dal** (*Ahad, Ash-Shamad, Yuulad, Ahad*). Ketika ke-1.506 sampel digabung pada skema *Unified* ditambah indikator konteks nomor ayat (`verse_is_1..4`), SVM RBF mendapatkan jumlah sampel latih 4 kali lebih banyak untuk membentuk bidang batas keputusan (*decision boundary*) yang jauh lebih general dibanding jika data dipecah menjadi ~370 sampel per ayat.

5. **"Apa keterbatasan sistem ini jika diuji langsung memakai mikrofon di ruang kelas yang bising?"**
   * **Jawaban:** *Noise* latar ruangan dapat memengaruhi pemotongan `librosa.effects.trim(top_db=25)` sehingga batas zona *Tail ROI (25% akhir)* bisa bergeser jika ada suara bising setelah pembicara selesai membaca. Solusi praktisnya adalah merekam di jarak dekat dengan mikrofon sehingga rasio sinyal suara utama jauh di atas *noise* ruangan.
