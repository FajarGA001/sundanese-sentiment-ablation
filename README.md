# An Ablation Study of Hybrid Conv1D–BiLSTM Architectures for Sundanese Sentiment Analysis on the NusaX-Senti Dataset

Proyek UAS Deep Learning (draft, belum melalui peer review).

**Pertanyaan penelitian:** seberapa besar kontribusi layer Conv1D, BiLSTM, dan Dense pada klasifikasi sentimen tiga kelas berbahasa Sunda, dan apakah tambahan kompleksitasnya sepadan dibanding baseline sederhana?

## Cara menjalankan ulang (Google Colab atau komputer lokal)

```bash
git clone https://github.com/FajarGA001/sundanese-sentiment-ablation
cd sundanese-sentiment-ablation
pip install -r requirements.txt
python train.py      # baseline + 5 susunan layer, pelatihan dan evaluasi
python analyze.py    # tabel, grafik, analisis kesalahan -> folder analysis/
```

Di Colab, awali tiap perintah dengan `!` (untuk `cd` gunakan `%cd`). Jika `pip install` versi torch gagal di Colab, lewati langkah itu karena library sudah tersedia.

- Seed: **42** untuk semua model neural.
- Eksperimen dijalankan di Google Colab (Python 3.13). Versi library ada di `requirements.txt`.
- Hasil di GPU bisa sedikit berbeda antar-run atau antar-perangkat.

## Dataset

[NusaX-Senti](https://github.com/IndoNLP/nusax), subset bahasa Sunda (500 latih, 100 validasi, 400 uji), lisensi data **CC BY-SA**. Salinannya ada di `data/`.
Sitasi: Winata et al., *NusaX: Multilingual Parallel Sentiment Dataset for 10 Indonesian Local Languages*, EACL 2023, doi:10.18653/v1/2023.eacl-main.57.

## Hasil (data uji, macro average)

| Model | Precision | Recall | F1 | Parameter |
|---|---|---|---|---|
| Baseline TF-IDF + regresi logistik | 0.774 | 0.717 | **0.724** | 9.189 |
| Usulan: Conv1D–BiLSTM–Dense | 0.553 | 0.546 | 0.494 | 452.707 |
| Tanpa Conv1D | 0.667 | 0.570 | 0.525 | 399.843 |
| Tanpa BiLSTM | 0.698 | 0.609 | 0.582 | 353.379 |
| Tanpa Dense | 0.613 | 0.568 | 0.536 | 444.643 |
| BiLSTM diganti Conv1D | 0.682 | 0.602 | 0.584 | 402.659 |

Baseline mengungguli semua model neural. Semua model neural overfit, dan menghapus atau mengganti BiLSTM menaikkan skor.

## Struktur

- `train.py`: model, pelatihan, evaluasi
- `analyze.py`: analisis hasil
- `data/`: dataset
- `results/`: metrik, prediksi, kurva loss, confusion matrix
- `analysis/`: ringkasan analisis dan gambar
- `CATATAN_LANJUTAN.md`: keterbatasan dan ide skripsi

Bobot model ada di arsip Zenodo: **https://doi.org/10.5281/zenodo.25700062**

## Lisensi dan pengakuan

Kode: lisensi MIT. Data: CC BY-SA (NusaX).
Kode dan dokumentasi disusun dengan bantuan asisten AI (Claude, Anthropic); eksperimen dijalankan oleh penulis.
