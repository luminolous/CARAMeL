# X3 R6: kalibrasi ulang dengan run berlabel agent uji — `2026-12-01_x3_r6`

Ditulis manual 2026-12-01 dari `R6_*/eval_metrics.csv`, `R6_*/eval_gains.csv`, dan `manifest.json`. Skrip: `experiments/x3_r6_recal.py`.

**Desain.** Tanpa melatih ulang. Per fold, n run (n = 10, 25) diambil dari `recal_pool` agent uji: hanya run `usable_for_success_head`, permutasi `default_rng(20261102)` atas `run_id` terurut, 10 run pertama bersarang di 25. Task `recal_pool` disjoint dari task uji (dicek pada split). p, ĉ H3, dan p' untuk run itu diprediksi dengan model X1 tersimpan, dengan fitur yang dibangun seperti pipeline X1. Hasil uji reproduksi pada baris test (6 fold) sama persis dengan prediksi X1 (selisih maksimum 0,0). τ/θ aturan (b), (d), dan cost-only H3 dikalibrasi ulang **hanya** pada n run itu (satuan token, satu agent sehingga bobot sama), lalu diterapkan pada baris test X1. R6_0 = kalibrasi X1 (run calib agent lain), dihitung dengan kode yang sama.

Jumlah run sukses dalam sampel per fold: n = 10, median 6 (rentang 3–9; 4 fold ≤ 3); n = 25, median 16,5 (11–20).

## Hasil (i) kalibrasi, Savings token / recall pooled / recall agent minimum

| Skema | ρ* | Kalibrasi | (b) | (d) | cost-only H3 | d − b (i) [CI] |
|---|---|---|---|---|---|---|
| P2 | 0,90 | agent lain (X1) | 18,3 / 0,909 / 0,746 (deepseek) | 27,9 / 0,881 / 0,640 (deepseek) | 24,1 / 0,896 / 0,683 (deepseek) | 9,6 [7,4, 11,7] |
| P2 | 0,90 | 10 run agent uji | 19,0 / 0,871 / 0,783 (gpt-5-mini) | 28,2 / 0,842 / 0,712 (glm-5) | 28,2 / 0,834 / 0,692 (glm-5) | 9,1 [6,9, 11,1] |
| P2 | 0,90 | 25 run agent uji | 16,7 / 0,899 / 0,868 (sonnet-4-5) | 24,4 / 0,886 / 0,808 (glm-5) | 23,2 / 0,884 / 0,791 (glm-5) | 7,6 [5,6, 9,7] |
| P2 | 0,95 | agent lain (X1) | 10,4 / 0,956 / 0,889 (deepseek) | 17,7 / 0,940 / 0,791 (deepseek) | 13,5 / 0,949 / 0,866 (deepseek) | 7,2 [5,3, 9,1] |
| P2 | 0,95 | 10 run agent uji | 19,0 / 0,871 / 0,783 (gpt-5-mini) | 28,2 / 0,842 / 0,712 (glm-5) | 28,2 / 0,834 / 0,692 (glm-5) | 9,1 [6,9, 11,1] |
| P2 | 0,95 | 25 run agent uji | 9,8 / 0,951 / 0,916 (sonnet-4-5) | 11,3 / 0,951 / 0,901 (kimi-k2-5) | 11,8 / 0,950 / 0,904 (glm-5) | 1,5 [−0,2, 3,2] |
| P1 | 0,90 | agent lain (X1) | 15,7 / 0,925 / 0,698 (deepseek) | 21,2 / 0,921 / 0,763 (deepseek) | 19,3 / 0,925 / 0,783 (gemini-3-flash) | 5,4 [3,0, 7,8] |
| P1 | 0,90 | 10 run agent uji | 8,9 / 0,949 / 0,859 (gpt-5-mini) | 17,6 / 0,910 / 0,513 (kimi-k2-5) | 16,0 / 0,915 / 0,526 (kimi-k2-5) | 8,6 [6,5, 10,7] |
| P1 | 0,90 | 25 run agent uji | 11,4 / 0,942 / 0,892 (gemini-3-flash) | 14,7 / 0,940 / 0,808 (glm-5) | 15,6 / 0,933 / 0,837 (glm-5) | 3,2 [1,1, 5,4] |
| P1 | 0,95 | agent lain (X1) | 8,4 / 0,963 / 0,807 (deepseek) | 12,0 / 0,961 / 0,873 (gemini-3-flash) | 11,1 / 0,962 / 0,879 (gemini-3-flash) | 3,6 [1,4, 5,6] |
| P1 | 0,95 | 10 run agent uji | 8,9 / 0,949 / 0,859 (gpt-5-mini) | 17,6 / 0,910 / 0,513 (kimi-k2-5) | 16,0 / 0,915 / 0,526 (kimi-k2-5) | 8,6 [6,5, 10,7] |
| P1 | 0,95 | 25 run agent uji | 7,5 / 0,963 / 0,915 (deepseek) | 7,4 / 0,976 / 0,884 (kimi-k2-5) | 7,8 / 0,974 / 0,881 (kimi-k2-5) | −0,1 [−1,8, 1,6] |

## Bacaan

- **10 run tidak cukup.** Dengan 3–9 run sukses, target 0,90 dan 0,95 sama-sama menuntut semua sukses dalam sampel tidak dihentikan, sehingga hasil 0,90 dan 0,95 identik. Recall pooled (d) di P2 turun ke 0,842, di bawah kalibrasi X1 (0,881). Recall agent minimum P1 turun ke 0,513 (kimi-k2-5).
- **25 run memperbaiki agent terburuk.** Recall agent minimum (d) di P2 @0,90 naik dari 0,640 (deepseek) ke 0,808 (glm-5), dan di P1 dari 0,763 ke 0,808. Recall pooled (d) P2 tetap di bawah target (0,886); @0,95 target tercapai (0,951).
- **d − b mengecil saat kalibrasi per agent membaik.** P2 @0,90: 9,6 → 9,1 (10 run) → 7,6 (25 run), CI tetap > 0. P2 @0,95 dengan 25 run: 1,5 [−0,2, 3,2], CI memuat 0. P1 @0,95 dengan 25 run: −0,1. Sebagian gain (i) dalam kalibrasi X1 berasal dari (d) yang menerima recall lebih rendah daripada (b); setelah recall (d) dan (b) setara (@0,95, 25 run), gain (i) hampir hilang.
- (d) − cost-only (i) tersedia di `eval_gains.csv`; tidak dibahas di sini.

## Keterbatasan

- Satu sampel per fold (seed tunggal). Dengan 10–25 run, variasi antar sampel besar dan tidak diukur di sini.
- (ii) dan (iii) tidak dipengaruhi kalibrasi; angka (ii)/(iii) di `eval_*.csv` R6 sama dengan X1.
- Kalibrasi memakai hanya run agent uji; varian gabungan (calib agent lain + run agent uji) tidak dijalankan.
