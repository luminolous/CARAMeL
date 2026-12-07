# X3: validitas dan robustness — `2026-11-24_x3`

Ringkasan ditulis manual 2026-11-24 dari `tables.md`, `eval_*.csv`, dan `diag_*.csv`. Cakupan: R1–R5, S1–S3, A1–A4 (EK18), P1 (12 fold) dan P2 (60 fold), semua selesai. Run ±4,1 jam (S 9, A1 46, A2 24, A3 116, A4 49 menit; R masing-masing 12 s). Diagnostik tambahan: `experiments/x3_diag.py`.

(i) = parameter dikalibrasi di calib; (ii) = matched-recall dan (iii) = AUSC, ambang dipilih di test, hanya diagnostik. Savings dan selisih dalam %/pp. CI 95% bootstrap berpasangan per `instance_id` (1000×).

## Jawaban

### 1. Apakah gain bergantung pada fitur biaya?

**Tidak pada grup fitur `cost_`. Gain berasal dari ĉ di dalam aturan.**

- Tanpa `cost_` (A1), d − b di P2: (i) 10,9 [8,7, 13,0] @0,90; (ii) 5,5 [3,4, 7,6] @0,90 dan 3,3 [1,5, 5,0] @0,95; (iii) 4,6 [3,0, 6,2]. X1: 9,6; 4,6; 3,1; 4,1. Savings (d) P2 (ii) @0,90: 22,9 vs 23,6 di X1.
- A1 di P1: (ii) 3,5 [1,4, 6,0] @0,90, (iii) 3,3 [1,6, 5,1], tetapi @0,95 CI memuat 0: (i) 1,0 [−0,9, 2,9], (ii) 1,2 [−0,6, 3,2].
- A1 bukan kondisi bebas biaya. H3 tetap memakai c_tok sebagai basis target relatif, dan ĉ tetap ada di aturan.
- Hanya `cost_` (A2): gain hilang pada (ii) @0,90 (P2 0,9 [−0,9, 2,0]; P1 −1,2 [−3,1, 0,7]) dan (iii) (P2 −0,3 [−1,3, 0,6]; P1 −0,7 [−2,1, 0,8]). Savings (d) P2 (ii) 20,2, di bawah X1. Pada (i) P1 gain A2 masih 5,4 [3,9, 7,0], tetapi recall (d) turun 0,929 → 0,889 terhadap (b). Tafsiran (tidak diuji): p dari fitur biaya sudah memuat sinyal yang sama dengan ĉ.
- Tanpa stacking (c − a, P2, (ii) @0,90): A1 6,2 [4,0, 8,5]; X1 5,1 [3,2, 7,5]; A2 −0,1 [−1,6, 1,3].
- **Aturan (a) tidak lebih baik dari shortcut S2 (step + log biaya kumulatif) di P2:** a − S2 (ii) −0,2 [−2,4, 1,6] @0,90, −1,1 [−2,9, 0,6] @0,95, (iii) 0,3 [−1,2, 1,7]. (d) lebih baik dari S2: 5,1 [3,0, 7,2], 2,4 [0,5, 4,4], (iii) 5,3 [3,5, 7,1]. Di P1, a − S2 (iii) 1,3 [0,1, 2,4]; (ii) memuat 0.

### 2. Seberapa besar P1 lebih optimistis daripada P2, dan apakah dijelaskan teks atau identitas task?

**Model utama tidak terlihat optimistis di P1 pada savings. Optimisme besar muncul begitu informasi task masuk.** Tabel memakai 5.088 run yang menjadi run uji di kedua skema (`diag_p1_minus_p2.csv`), matched-recall 0,90. AUROC = rata-rata per agent, p@50.

| Kondisi | Aturan | P1 | P2 | P1 − P2 [CI] | AUROC P1 / P2 |
|---|---|---|---|---|---|
| X1 utama | (d) | 23,7 | 23,8 | −0,1 [−1,4, 1,3] | 0,658 / 0,635 |
| X1 utama | (b) | 20,1 | 18,7 | 1,5 [−0,3, 3,0] | |
| A1 `beh_` | (d) | 23,3 | 23,0 | 0,3 [−1,6, 2,0] | 0,637 / 0,616 |
| A1 `beh_` | (b) | 19,7 | 17,3 | 2,5 [0,7, 4,5] | |
| A2 `cost_` | (d) | 17,3 | 19,6 | −2,2 [−3,6, −0,2] | 0,653 / 0,617 |
| A3 + `txt_` | (d) | 23,2 | 25,1 | −1,9 [−3,5, −0,3] | 0,662 / 0,640 |
| A4 + `task_` | (d) | 40,2 | 21,3 | 18,9 [14,8, 21,9] | 0,914 / 0,507 |
| A4 + `task_` | (a) | 37,9 | 10,9 | 26,9 [22,4, 31,4] | |
| S1 task identity | (a) | 43,0 | 12,4 | 30,6 [26,4, 34,9] | 0,941 / 0,490 |
| S2 panjang + biaya | (a) | 18,0 | 18,0 | 0,0 [−0,9, 0,8] | 0,682 / 0,634 |

- `txt_` (A3) tidak memberi optimisme P1. `task_` (A4) memberi +18,9 pp pada (d). S1, yang hanya memakai resolve rate task dari agent lain dan nomor step, memberi AUROC P1 setinggi A4. Ini konsisten dengan model mengenali task yang sudah terlihat; penghafalan teks tidak diuji langsung. Model dengan ablasi lain menunjukkan selisih kecil dengan arah campuran ((a) dan (b) A1 positif, A2 negatif).
- Di P2 `task_` merugikan (semua run): (a) (ii) 10,7 vs 18,3 di X1, (d) 21,7 vs 23,6, AUROC p@50 0,528 vs 0,645. Hasil ini sejalan dengan EK7. d − b A4 P2 besar (10,9) karena (b) jatuh ke 10,8, bukan karena (d) naik.
- AUROC P1 lebih tinggi sekitar 0,02–0,05 di kondisi tanpa task.
- Pada (i), savings (d) P2 (27,9) lebih tinggi dari P1 (21,2), tetapi recall-nya lebih rendah (0,881 vs 0,921). (i) tidak bisa dipakai menilai optimisme.
- Selisih ini tidak murni efek task terlihat: fold P1 dilatih pada 425 task, fold P2 pada 340 task.

### 3. Apakah kesimpulan X1 berubah di USD atau tanpa kandidat leakage?

- **Tanpa 61 kandidat leakage (R5): tidak.** d − b P2 (ii) 4,5 [2,8, 6,7] @0,90, 3,1 [1,4, 5,2] @0,95, (iii) 4,2 [2,6, 5,9]. Run uji yang keluar: 40 di P1 (5.088 → 5.048), 61 di P2 (5.983 → 5.922). Run kandidat dibuang dari kalibrasi dan evaluasi saja; model X1 tetap melihatnya di train.
- **k_min 5 (R1) dan kalibrasi pooled (R2): tidak.** P2 (ii) 4,5 dan 4,6; (iii) 4,0 dan 4,1; (i) 9,8 dan 9,0.
- **USD: tanda tetap positif, tetapi (d) tidak memenuhi target recall.** P2 @0,90:

| Satuan | d − b (i) | d − b (ii) | d − b (iii) | Recall (d) pooled (i) | Recall agent min (d) (i) | Recall agent min (d) / (b) (ii) |
|---|---|---|---|---|---|---|
| token (X1) | 9,6 | 4,6 [2,5, 6,7] | 4,1 | 0,881 | 0,640 (deepseek) | 0,763 / 0,777 |
| USD caching (R3) | 22,0 [20,3, 23,6] | 5,1 [3,2, 6,9] | 4,9 [3,4, 6,3] | 0,793 | 0,174 (opus-4-5) | 0,544 / 0,777 |
| USD tanpa caching (R4) | 27,6 [25,4, 29,8] | 14,0 [11,9, 16,3] | 12,3 [10,8, 13,9] | 0,828 | 0,432 (opus-4-5) | 0,680 / 0,777 |

- **Sebab yang didukung data: harga antar agent.** Recall (d) @0,90 (i) per agent berkorelasi negatif dengan harga efektif per token: Spearman −0,83 (P1) dan −0,85 (P2) untuk R3, −0,95 dan −0,96 untuk R4 (12 agent, `diag_usd_price.csv`). Agent murah hampir tidak pernah dihentikan (recall ≈ 1,00, savings ≈ 0). opus-4-5, opus-4-6, dan gemini-3-pro dihentikan berat (recall 0,17–0,41 di R3 P2). τ dalam USD tidak transfer ke agent dengan harga berbeda. Harga bukan satu-satunya faktor: gemini-3-pro dan sonnet-4-5 sama-sama ±0,62 USD/Mtok, recall 0,193 dan 0,989.
- d − b (i) di USD tidak boleh dibaca sebagai gain. (ii) dan (iii) di USD juga sebagian besar mencerminkan agent mana yang dihentikan, karena satu ambang berlaku untuk semua agent.

## Temuan lain

- **S3 tidak mengukur identitas agent di skema mana pun.** `experiment-plan.md` X3 menyebut S3 hanya bermakna di P2, tetapi agent uji juga tidak ada di train pada semua fold P2. S3 P2 tinggal `beh_k` dengan kategori agent yang tidak dikenal. **Keputusan user 2026-12-01: S3 ditulis "tidak berlaku" di P1 dan P2 pada Tabel 3.** Angka S3 P2 (baseline `beh_k`) tetap di `S/eval_*.csv`, tidak boleh dibaca sebagai efek identitas agent.
- AUROC p@50 P2: S3 (praktis `beh_k` saja) 0,674 dan S2 0,644 vs model utama 0,645. Baseline dua fitur menyamai atau melebihi model utama yang juga memuat `beh_k`. Rata-rata per fold, tanpa CI. AUROC@q diambil di q% panjang run, jadi nomor step di titik itu memuat panjang total run; ini menguntungkan semua model yang memakai step, sehingga AUROC ini tidak sama dengan kemampuan online pada step tetap.
- S1 di P2 tidak informatif secara konstruksi: task uji tidak ada di train, fiturnya konstan.

## Status dan keterbatasan

- EK7, EK12, EK13, EK17, EK18 DIKONFIRMASI. EK3–EK6, EK9–EK11, EK14, EK16 masih USULAN. Konversi USD (ĉ_token × c_usd_k / c_tok_k) dipilih agent dan belum dikonfirmasi user.
- S1–S3 hanya aturan (a). A1–A4 dilatih dengan stacking; kolom (c) − (a) adalah pembanding tanpa stacking. H3 dipilih setelah angka test P2 X2 dilihat (EK13) dan dipakai juga di A1–A4.
- Selisih antar kondisi (misalnya A1 vs X1) tidak punya CI berpasangan. Seed tunggal. CI tidak memuat variasi pelatihan. Banyak kombinasi tanpa koreksi perbandingan ganda.
- Catatan `tables.md` tentang A1 sempat salah (menyebut A1 tanpa stacking) dan diperbaiki dengan `--summary-only`; angka tidak berubah. `manifest.json` di root run ditulis setelah run selesai; R1–R5 dan X1 tidak melatih model sehingga tidak punya manifest sendiri.

# Tabel 3

Kondisi R memakai prediksi X1 (`x1_main/2026-11-24_x1`) tanpa melatih ulang; A dan S melatih ulang (EK18, ablasi dikonfirmasi user). Savings = % biaya satuan kondisi (token; USD di R3/R4). Baris X1 dihitung dengan kode yang sama sebagai pembanding. (i) = Savings@0,90 kalibrasi; (ii) = matched-recall 0,90 (diagnostik, ambang dipilih di test); AUROC@q = rata-rata per fold. Recall dilaporkan pooled dan minimum per agent (EK17).

R3/R4: ĉ (token) dikonversi ke USD dengan harga tercampur run itu sendiri sampai step k (c_usd_k / c_tok_k, dari harga resmi; kausal, tidak memakai statistik agent lain). Parameter (a) dan (b) tidak bergantung pada satuan (skornya p); yang berubah hanya savings. τ (c, d) dikalibrasi ulang di USD.

A1–A4 dilatih dengan stacking p' pada ĉ. Kolom (c) − (a) adalah pembanding tanpa stacking: di sana p' = p, jadi (b) ≡ (a) dan (d) ≡ (c). H3 memakai c_tok sebagai basis target relatif di semua kondisi, juga A1. S1–S3: hanya (a) pada probabilitas baseline; (b), (d), d − b tidak terdefinisi. S3: tidak berlaku di P1 dan P2 (keputusan user 2026-12-01): agent uji tidak pernah ada di train pada kedua skema. Angka S3 tetap di `S/eval_*.csv`.

## P1: Tabel 3 (ρ* = 0,90)

| Kondisi | (a) Sav / recall | (b) Sav / recall | (d) Sav / recall | (d) recall agent min | d − b (i) [CI] | d − b (ii) [CI] | c − a (ii) [CI] | AUROC p@25/50/75 | AUROC p'@50 |
|---|---|---|---|---|---|---|---|---|---|
| X1 utama (`beh_`+`cost_`) | 14.8 / 0.922 | 15.7 / 0.925 | 21.2 / 0.921 | 0.763 (deepseek-3-2-high) | 5.4 [3.0, 7.8] | 3.5 [1.4, 6.3] | 5.3 [2.4, 8.1] | 0.612/0.658/0.671 | 0.661 |
| A1 `beh_` saja | 15.2 / 0.920 | 17.0 / 0.914 | 20.9 / 0.912 | 0.739 (deepseek-3-2-high) | 3.9 [1.7, 6.2] | 3.5 [1.4, 6.0] | 5.0 [3.1, 7.5] | 0.604/0.637/0.656 | 0.644 |
| A2 `cost_` saja | 14.9 / 0.926 | 14.1 / 0.929 | 19.5 / 0.889 | 0.559 (deepseek-3-2-high) | 5.4 [3.9, 7.0] | -1.2 [-3.1, 0.7] | 1.1 [-0.6, 3.4] | 0.596/0.653/0.671 | 0.660 |
| A3 + `txt_` | 14.4 / 0.929 | 15.7 / 0.928 | 20.5 / 0.917 | 0.793 (deepseek-3-2-high) | 4.8 [2.6, 7.1] | 3.3 [1.0, 6.0] | 4.2 [1.7, 7.1] | 0.610/0.662/0.677 | 0.665 |
| A4 + `task_` | 32.8 / 0.934 | 35.0 / 0.928 | 40.8 / 0.899 | 0.810 (deepseek-3-2-high) | 5.8 [2.1, 9.4] | 1.7 [-1.3, 4.1] | 1.8 [-0.5, 4.4] | 0.909/0.914/0.913 | 0.912 |
| R1 k_min = 5 | 14.8 / 0.922 | 15.7 / 0.925 | 21.0 / 0.921 | 0.763 (deepseek-3-2-high) | 5.3 [3.0, 7.6] | 3.5 [1.4, 6.0] | 4.9 [2.2, 7.9] | 0.612/0.658/0.671 | 0.661 |
| R2 kalibrasi pooled | 14.9 / 0.922 | 15.8 / 0.925 | 21.2 / 0.921 | 0.763 (deepseek-3-2-high) | 5.3 [3.0, 7.6] | 3.5 [1.4, 6.3] | 5.3 [2.4, 8.1] | 0.612/0.658/0.671 | 0.661 |
| R3 USD (caching) | 9.3 / 0.922 | 9.5 / 0.925 | 34.4 / 0.796 | 0.120 (gemini-3-pro-high) | 24.8 [22.9, 26.6] | 6.6 [4.7, 8.4] | 6.9 [4.8, 9.1] | 0.612/0.658/0.671 | 0.661 |
| R4 USD (tanpa caching) | 11.4 / 0.922 | 11.8 / 0.925 | 38.7 / 0.863 | 0.532 (claude-4-5-opus-high) | 26.9 [24.5, 29.4] | 16.7 [14.2, 18.9] | 17.1 [14.3, 19.8] | 0.612/0.658/0.671 | 0.661 |
| R5 tanpa 61 kandidat leakage | 14.9 / 0.922 | 15.8 / 0.925 | 20.9 / 0.921 | 0.763 (deepseek-3-2-high) | 5.1 [2.7, 7.5] | 3.5 [1.4, 6.1] | 4.7 [2.1, 7.9] | 0.613/0.659/0.672 | 0.662 |
| S1 task identity | 44.3 / 0.892 (min 0.808 glm-5-high) | – | – | – | – | – | – | 0.937/0.941/0.943 | – |
| S2 panjang + biaya kumulatif | 13.8 / 0.935 (min 0.692 deepseek-3-2-high) | – | – | – | – | – | – | 0.657/0.682/0.687 | – |
| S3 model identity | tidak berlaku | – | – | – | – | – | – | – | – |

## P2: Tabel 3 (ρ* = 0,90)

| Kondisi | (a) Sav / recall | (b) Sav / recall | (d) Sav / recall | (d) recall agent min | d − b (i) [CI] | d − b (ii) [CI] | c − a (ii) [CI] | AUROC p@25/50/75 | AUROC p'@50 |
|---|---|---|---|---|---|---|---|---|---|
| X1 utama (`beh_`+`cost_`) | 18.8 / 0.905 | 18.3 / 0.909 | 27.9 / 0.881 | 0.640 (deepseek-3-2-high) | 9.6 [7.4, 11.7] | 4.6 [2.5, 6.7] | 5.1 [3.2, 7.5] | 0.595/0.645/0.655 | 0.649 |
| A1 `beh_` saja | 14.0 / 0.916 | 15.4 / 0.916 | 26.3 / 0.880 | 0.699 (gemini-3-flash-high) | 10.9 [8.7, 13.0] | 5.5 [3.4, 7.6] | 6.2 [4.0, 8.5] | 0.582/0.626/0.633 | 0.635 |
| A2 `cost_` saja | 26.5 / 0.860 | 25.9 / 0.864 | 27.0 / 0.856 | 0.397 (deepseek-3-2-high) | 1.1 [-0.1, 2.3] | 0.9 [-0.9, 2.0] | -0.1 [-1.6, 1.3] | 0.586/0.621/0.648 | 0.619 |
| A3 + `txt_` | 19.5 / 0.903 | 19.6 / 0.910 | 27.9 / 0.890 | 0.709 (deepseek-3-2-high) | 8.3 [6.1, 10.4] | 4.8 [2.8, 7.4] | 7.0 [4.5, 9.3] | 0.588/0.645/0.650 | 0.650 |
| A4 + `task_` | 10.3 / 0.900 | 11.6 / 0.897 | 22.0 / 0.907 | 0.714 (deepseek-3-2-high) | 10.4 [7.3, 13.6] | 10.9 [8.3, 13.8] | 11.2 [8.6, 14.7] | 0.517/0.528/0.526 | 0.530 |
| R1 k_min = 5 | 18.8 / 0.905 | 18.3 / 0.909 | 28.1 / 0.879 | 0.634 (deepseek-3-2-high) | 9.8 [7.6, 11.9] | 4.5 [2.4, 6.6] | 5.0 [3.2, 7.4] | 0.595/0.645/0.655 | 0.649 |
| R2 kalibrasi pooled | 19.3 / 0.902 | 19.1 / 0.904 | 28.0 / 0.880 | 0.640 (deepseek-3-2-high) | 9.0 [6.8, 11.2] | 4.6 [2.5, 6.7] | 5.1 [3.2, 7.5] | 0.595/0.645/0.655 | 0.649 |
| R3 USD (caching) | 13.9 / 0.905 | 13.1 / 0.909 | 35.1 / 0.793 | 0.174 (claude-4-5-opus-high) | 22.0 [20.3, 23.6] | 5.1 [3.2, 6.9] | 5.3 [3.4, 7.3] | 0.595/0.645/0.655 | 0.649 |
| R4 USD (tanpa caching) | 18.2 / 0.905 | 17.1 / 0.909 | 44.7 / 0.828 | 0.432 (claude-4-5-opus-high) | 27.6 [25.4, 29.8] | 14.0 [11.9, 16.3] | 14.5 [11.7, 16.5] | 0.595/0.645/0.655 | 0.649 |
| R5 tanpa 61 kandidat leakage | 18.3 / 0.907 | 17.8 / 0.912 | 27.8 / 0.880 | 0.638 (deepseek-3-2-high) | 10.0 [7.9, 12.2] | 4.5 [2.8, 6.7] | 5.1 [3.3, 7.6] | 0.595/0.645/0.655 | 0.649 |
| S1 task identity | 17.4 / 0.906 (min 0.660 deepseek-3-2-high) | – | – | – | – | – | – | 0.427/0.472/0.547 | – |
| S2 panjang + biaya kumulatif | 21.8 / 0.873 (min 0.589 deepseek-3-2-high) | – | – | – | – | – | – | 0.595/0.644/0.678 | – |
| S3 model identity | tidak berlaku | – | – | – | – | – | – | – | – |

