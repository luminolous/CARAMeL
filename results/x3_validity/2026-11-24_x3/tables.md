# X3: validitas dan robustness — `2026-11-24_x3`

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

