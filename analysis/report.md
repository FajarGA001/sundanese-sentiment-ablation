# Analisis hasil

## Perbandingan model (data uji)

```
           precision  recall  macro_f1  delta_vs_proposed  ci95_low  ci95_high  params  seconds
model                                                                                          
baseline      0.7744  0.7174    0.7244             0.2303    0.1785     0.2830    9189      NaN
proposed      0.5525  0.5462    0.4942             0.0000    0.0000     0.0000  452707   4.1185
no_conv       0.6672  0.5697    0.5250             0.0308   -0.0051     0.0695  399843   5.6219
no_lstm       0.6984  0.6091    0.5824             0.0883    0.0431     0.1333  353379   1.1313
no_dense      0.6135  0.5683    0.5362             0.0420    0.0031     0.0823  444643   3.4296
conv_conv     0.6818  0.6019    0.5837             0.0895    0.0462     0.1344  402659   1.3211
```

## Layer paling berpengaruh

Tidak ada layer yang penghapusannya menurunkan macro-F1.
Catatan: hanya satu seed (42).

## Overfitting / underfitting

```
           epoch_valid_loss_min  valid_loss_min  train_loss_akhir  valid_loss_akhir  gap_akhir
model                                                                                         
proposed                      3          0.9790            0.1038            1.8972     1.7934
no_conv                      11          0.8575            0.1426            1.6379     1.4953
no_lstm                      10          0.8687            0.1110            1.0447     0.9336
no_dense                      5          0.8901            0.1033            1.9519     1.8486
conv_conv                     5          0.9538            0.1291            1.3139     1.1849
```
Overfitting: loss latih terus turun, loss validasi naik setelah titik minimum. Underfitting: keduanya tetap tinggi.

## Pasangan kesalahan (baris = label asli, kolom = prediksi)

```
pred      negative  neutral  positive
label                                
negative         0        6        38
neutral         51        0        40
positive        18        1         0
```

## Tingkat kesalahan menurut panjang

```
         count   mean
panjang              
1-10        55  0.600
11-20      118  0.542
21-40      148  0.243
>40         79  0.266
```

## Tingkat kesalahan menurut porsi_oov

```
           count   mean
porsi_oov              
0-10%        119  0.269
10-20%       154  0.331
20-30%        75  0.453
>30%          52  0.712
```

## 10 contoh salah prediksi (isi dugaan penyebabnya sendiri)

1. [asli: neutral | prediksi: negative | OOV 40%] Anjeunna biasa ngagaleuh tisu paseo
2. [asli: positive | prediksi: negative | OOV 27%] Beus harapan jaya langkung mereunah dibandingkeun sareung nu sanesna mah.
3. [asli: negative | prediksi: positive | OOV 23%] Sedih pisan ningali laut nu ayeuna kotor dijantenkeun tempat miceun runtah sembarangan.
4. [asli: neutral | prediksi: positive | OOV 26%] Telekomunikasi sanes pikeun kota besar hungkul, tapi oge nyampe ka daerah pelosok sareng perbatasan negara cc: Telkomsel
5. [asli: negative | prediksi: neutral | OOV 0%] Arurang pan silih teu resep ti 4 tahun kamari. 
6. [asli: positive | prediksi: neutral | OOV 12%] Karak ge bieu nepi barangna, alus ning
7. [asli: neutral | prediksi: negative | OOV 10%] Pupuhu dpr ngahargaan pilkada sakaligus anu lumangsung sacara damai.
8. [asli: positive | prediksi: negative | OOV 15%] Tempatna ngenaheun. Raos deui. Pangaosna teu awis teuing. Embena henteu bau. Pokona mah, disarankeun pikeun anu resep kuliner daging kambing.
9. [asli: negative | prediksi: positive | OOV 12%] Nyobian kanggo buka puasa di dieu. Ku pangaos nu kagolong awis di antara hotel berbintang sakelasna, rasa nu ditawiskeun nguciwakeun pisan. Pastana hambar, tuangeun nu sanes oge hambar. Beda pisan sareng nu biasa ditawiskeun. Sareng pelayananna oge kirang profesional sawaktos ngalakukeun pembayaran ngaggo kartu keredit.
10. [asli: neutral | prediksi: positive | OOV 22%] Kanggo kakak admin punten doooooonk waler pesan langsung abdi

## Kinerja vs parameter vs waktu latih

```
           macro_f1  params  seconds
model                               
proposed     0.4942  452707   4.1185
no_conv      0.5250  399843   5.6219
no_lstm      0.5824  353379   1.1313
no_dense     0.5362  444643   3.4296
conv_conv    0.5837  402659   1.3211
```

## Tabel arsitektur model usulan

```
        layer  output_size    activation  params
0   Embedding          100             -  306400
1  Conv1D k=3          128          ReLU   38528
2      BiLSTM          128  tanh/sigmoid   99328
3       Dense           64          ReLU    8256
4      Output            3       softmax     195
```
