# Catatan lanjutan

## Yang berhasil
- Eksperimen berjalan dengan satu skrip pada split resmi NusaX-Senti.
- Baseline TF-IDF + regresi logistik mencapai macro-F1 0,724.
- Ablasi menunjukkan BiLSTM sebagai layer yang paling memengaruhi hasil.

## Yang gagal
- Model usulan (0,494) kalah dari baseline dan dari semua variasinya.
- Semua model neural overfit.
- Kelas netral hampir tidak dikenali model usulan (5 dari 96).

## Keterbatasan
- Hanya satu seed.
- Validasi hanya 100 kalimat, sehingga pemilihan checkpoint tidak stabil.
- Hyperparameter tidak dituning, termasuk baseline.
- Embedding diinisialisasi acak.
- Data merupakan terjemahan dari bahasa Indonesia dan tidak khusus Sunda Banten.

## 3 ide pengembangan skripsi
1. **Encoder pralatih untuk bahasa Sunda.** Bandingkan NusaBERT dengan model sekarang, ditambah minimal 2 hidden layer yang dilatih, diuji dengan beberapa seed.
2. **Korpus sentimen Sunda Banten asli.** Kumpulkan dan anotasi teks asli (dengan izin dan penyamaran data pribadi), lalu uji seberapa baik model berbasis data terjemahan berlaku pada data tersebut.
3. **Penanganan negasi dan kata tak dikenal.** Uji tokenisasi subword atau karakter serta augmentasi data, dengan set uji khusus kalimat bernegasi (misalnya "teu kuciwa").
