# Gerbang E0 — `2026-11-23_gate`

Dibuat dari `metrics.csv`, `per_agent.csv` dan `outcomes.parquet` run ini (`experiments/x0_gate.py`). Savings dalam % token (poin persen untuk selisih). Recall = fraksi run uji sukses yang tidak dihentikan, CI Clopper–Pearson 95%. Kalibrasi stratified per agent (EK9), k_min = 3. Head: SuccessHead, StackedSuccessHead, CostHead H2. Keputusan EK3–EK5, EK9–EK12, EK14, EK16 berstatus USULAN; penyesuaian EK10 untuk Success Head dikonfirmasi user (2026-11-23).

Run uji yang dievaluasi (usable Success Head): P1 5,088, P2 5,983. Run uji tidak berlabel/infra dikeluarkan (lihat `manifest.json`, `n_test_runs_unusable`; run tanpa step tidak punya baris prediksi).

## Savings@ρ* dan recall empiris

| Skema | ρ* | Aturan | Savings (%) | CI bootstrap | Recall | CI recall |
|---|---|---|---|---|---|---|
| P1 | 0.90 | (a) threshold | 33.9 | [29.1, 38.8] | 0.933 | [0.924, 0.941] |
| P1 | 0.90 | (b) threshold + stacking | 33.3 | [28.6, 38.1] | 0.930 | [0.921, 0.938] |
| P1 | 0.90 | O-cost | 41.7 | [37.8, 45.4] | 0.934 | [0.926, 0.942] |
| P1 | 0.90 | O-outcome | 40.4 | [36.0, 44.5] | 1.000 | [0.999, 1.000] |
| P1 | 0.90 | Budget cap (step) | 15.1 | [13.2, 17.1] | 0.922 | [0.912, 0.930] |
| P1 | 0.90 | Budget cap (token) | 13.5 | [11.6, 15.3] | 0.937 | [0.928, 0.944] |
| P1 | 0.95 | (a) threshold | 29.4 | [24.8, 34.1] | 0.950 | [0.943, 0.957] |
| P1 | 0.95 | (b) threshold + stacking | 30.2 | [25.4, 34.9] | 0.946 | [0.938, 0.953] |
| P1 | 0.95 | O-cost | 31.7 | [27.7, 35.3] | 0.965 | [0.958, 0.971] |
| P1 | 0.95 | O-outcome | 40.4 | [36.0, 44.5] | 1.000 | [0.999, 1.000] |
| P1 | 0.95 | Budget cap (step) | 8.3 | [6.8, 9.8] | 0.966 | [0.959, 0.971] |
| P1 | 0.95 | Budget cap (token) | 7.8 | [6.2, 9.4] | 0.972 | [0.966, 0.977] |
| P2 | 0.90 | (a) threshold | 10.9 | [8.9, 13.0] | 0.897 | [0.887, 0.906] |
| P2 | 0.90 | (b) threshold + stacking | 9.6 | [7.5, 11.9] | 0.905 | [0.896, 0.914] |
| P2 | 0.90 | O-cost | 49.6 | [46.3, 52.6] | 0.878 | [0.868, 0.888] |
| P2 | 0.90 | O-outcome | 40.4 | [36.1, 44.7] | 1.000 | [0.999, 1.000] |
| P2 | 0.90 | Budget cap (step) | 20.3 | [18.4, 22.4] | 0.882 | [0.872, 0.891] |
| P2 | 0.90 | Budget cap (token) | 21.6 | [19.5, 23.8] | 0.879 | [0.869, 0.889] |
| P2 | 0.95 | (a) threshold | 6.2 | [4.7, 7.9] | 0.944 | [0.936, 0.950] |
| P2 | 0.95 | (b) threshold + stacking | 5.6 | [3.8, 7.5] | 0.949 | [0.942, 0.955] |
| P2 | 0.95 | O-cost | 37.5 | [34.1, 40.8] | 0.930 | [0.922, 0.937] |
| P2 | 0.95 | O-outcome | 40.4 | [36.1, 44.7] | 1.000 | [0.999, 1.000] |
| P2 | 0.95 | Budget cap (step) | 14.0 | [12.3, 15.8] | 0.933 | [0.925, 0.940] |
| P2 | 0.95 | Budget cap (token) | 15.0 | [13.1, 17.0] | 0.927 | [0.919, 0.935] |

## Δ = Savings(O-cost) − Savings(b)

| Skema | ρ* | Δ (pp) | CI 95% bootstrap (pp) | b − a (pp) | CI (pp) |
|---|---|---|---|---|---|
| P1 | 0.90 | 8.5 | [4.8, 11.9] | -0.7 | [-1.9, 0.5] |
| P1 | 0.95 | 1.5 | [-2.0, 4.9] | 0.8 | [-0.2, 1.8] |
| P2 | 0.90 | 39.9 | [36.2, 43.7] | -1.3 | [-2.8, 0.6] |
| P2 | 0.95 | 31.9 | [28.2, 35.4] | -0.6 | [-1.7, 0.7] |

**Keputusan menurut EK12 (P2, ρ* = 0,90):** Δ = 39.9 pp [36.2, 43.7] → LANJUT ke X2/X1 (Δ ≥ 3 pp). EK12 berstatus USULAN; keputusan akhir di tangan user.

## Per agent, P2, ρ* = 0,90

| Agent | (a) savings / recall | (b) savings / recall | O-cost savings / recall | n run | n sukses |
|---|---|---|---|---|---|
| claude-4-5-haiku-high | 13.3 / 0.860 | 13.9 / 0.869 | 59.2 / 0.794 | 500 | 335 |
| claude-4-5-opus-high | 11.2 / 0.898 | 10.9 / 0.888 | 23.4 / 0.977 | 500 | 384 |
| claude-4-5-sonnet-high | 7.2 / 0.924 | 8.9 / 0.902 | 23.4 / 0.955 | 498 | 356 |
| claude-4-6-opus | 9.0 / 0.939 | 9.9 / 0.913 | 28.1 / 0.979 | 500 | 378 |
| deepseek-3-2-high | 11.1 / 0.869 | 8.8 / 0.911 | 75.3 / 0.586 | 500 | 350 |
| gemini-3-flash-high | 12.3 / 0.868 | 9.8 / 0.889 | 52.2 / 0.760 | 496 | 379 |
| gemini-3-pro-high | 11.2 / 0.878 | 7.2 / 0.912 | 49.3 / 0.839 | 489 | 353 |
| glm-5-high | 9.7 / 0.915 | 8.5 / 0.915 | 58.1 / 0.841 | 500 | 364 |
| gpt-5-2-high | 10.6 / 0.890 | 9.0 / 0.923 | 24.0 / 0.978 | 500 | 364 |
| gpt-5-mini | 10.5 / 0.922 | 10.7 / 0.918 | 3.5 / 1.000 | 500 | 281 |
| kimi-k2-5-high | 8.7 / 0.918 | 9.6 / 0.921 | 33.3 / 0.946 | 500 | 354 |
| minimax-2-5-high | 11.9 / 0.881 | 9.5 / 0.902 | 51.3 / 0.892 | 500 | 379 |

Rata-rata makro per agent (savings, %, ρ* = 0,90): P1 (a) threshold 34.2; P1 (b) threshold + stacking 33.2; P1 O-cost 33.7; P2 (a) threshold 10.6; P2 (b) threshold + stacking 9.7; P2 O-cost 40.1

## Diagnostik (bukan hasil deployable)

Matched-recall savings: θ dipilih di test (satu θ untuk semua fold dalam skema) sehingga recall uji ≥ ρ*.

| Skema | ρ* | (a) | (b) | O-cost |
|---|---|---|---|---|
| P1 | 0.90 | 38.2 | 37.4 | 49.8 |
| P1 | 0.95 | 28.7 | 29.2 | 37.7 |
| P2 | 0.90 | 9.8 | 10.6 | 45.0 |
| P2 | 0.95 | 5.3 | 5.3 | 31.8 |

| Skema | Item | Metrik | Nilai |
|---|---|---|---|
| P1 | p | auroc@0.25 | 0.885 |
| P1 | p | auroc@0.5 | 0.889 |
| P1 | p | auroc@0.75 | 0.884 |
| P1 | p_stack | auroc@0.25 | 0.879 |
| P1 | p_stack | auroc@0.5 | 0.882 |
| P1 | p_stack | auroc@0.75 | 0.875 |
| P1 | c_hat | mae_tok | 734,521 |
| P1 | c_hat | bias_tok | -384,633 |
| P1 | a | ausc | 0.350 |
| P1 | b | ausc | 0.344 |
| P1 | ocost | ausc | 0.464 |
| P1 | budget_step | ausc | 0.169 |
| P1 | budget_token | ausc | 0.175 |
| P2 | p | auroc@0.25 | 0.490 |
| P2 | p | auroc@0.5 | 0.501 |
| P2 | p | auroc@0.75 | 0.505 |
| P2 | p_stack | auroc@0.25 | 0.488 |
| P2 | p_stack | auroc@0.5 | 0.494 |
| P2 | p_stack | auroc@0.75 | 0.495 |
| P2 | c_hat | mae_tok | 832,841 |
| P2 | c_hat | bias_tok | -555,570 |
| P2 | a | ausc | 0.102 |
| P2 | b | ausc | 0.104 |
| P2 | ocost | ausc | 0.419 |
| P2 | budget_step | ausc | 0.173 |
| P2 | budget_token | ausc | 0.179 |

## Recall jauh dari target (selisih > 3 pp)

- Pooled P1 (a) threshold ρ*=0.90: recall 0.933
- Pooled P1 (b) threshold + stacking ρ*=0.90: recall 0.930
- Pooled P1 Budget cap (token) ρ*=0.90: recall 0.937
- Pooled P1 O-cost ρ*=0.90: recall 0.934
- Per agent P1 gemini-3-flash-high (a) threshold ρ*=0.90: recall 0.870 (n sukses 323)
- Per agent P1 gemini-3-flash-high (a) threshold ρ*=0.95: recall 0.913 (n sukses 323)
- Per agent P1 minimax-2-5-high (a) threshold ρ*=0.95: recall 0.913 (n sukses 321)
- Per agent P1 gemini-3-flash-high (b) threshold + stacking ρ*=0.90: recall 0.820 (n sukses 323)
- Per agent P1 gemini-3-flash-high (b) threshold + stacking ρ*=0.95: recall 0.848 (n sukses 323)
- Per agent P1 minimax-2-5-high (b) threshold + stacking ρ*=0.95: recall 0.916 (n sukses 321)
- Per agent P1 deepseek-3-2-high Budget cap (step) ρ*=0.90: recall 0.590 (n sukses 295)
- Per agent P1 glm-5-high Budget cap (step) ρ*=0.90: recall 0.808 (n sukses 307)
- Per agent P1 deepseek-3-2-high Budget cap (step) ρ*=0.95: recall 0.807 (n sukses 295)
- Per agent P1 glm-5-high Budget cap (step) ρ*=0.95: recall 0.896 (n sukses 307)
- Per agent P1 deepseek-3-2-high Budget cap (token) ρ*=0.90: recall 0.739 (n sukses 295)
- Per agent P1 deepseek-3-2-high Budget cap (token) ρ*=0.95: recall 0.895 (n sukses 295)
- Per agent P1 deepseek-3-2-high O-cost ρ*=0.90: recall 0.746 (n sukses 295)
- Per agent P1 deepseek-3-2-high O-cost ρ*=0.95: recall 0.888 (n sukses 295)
- Per agent P1 glm-5-high O-cost ρ*=0.95: recall 0.919 (n sukses 307)
- Per agent P2 claude-4-5-haiku-high (a) threshold ρ*=0.90: recall 0.860 (n sukses 335)
- Per agent P2 deepseek-3-2-high (a) threshold ρ*=0.90: recall 0.869 (n sukses 350)
- Per agent P2 gemini-3-flash-high (a) threshold ρ*=0.90: recall 0.868 (n sukses 379)
- Per agent P2 claude-4-5-haiku-high (a) threshold ρ*=0.95: recall 0.904 (n sukses 335)
- Per agent P2 gemini-3-flash-high (a) threshold ρ*=0.95: recall 0.916 (n sukses 379)
- Per agent P2 claude-4-5-haiku-high (b) threshold + stacking ρ*=0.90: recall 0.869 (n sukses 335)
- Per agent P2 claude-4-5-haiku-high Budget cap (step) ρ*=0.90: recall 0.821 (n sukses 335)
- Per agent P2 deepseek-3-2-high Budget cap (step) ρ*=0.90: recall 0.463 (n sukses 350)
- Per agent P2 glm-5-high Budget cap (step) ρ*=0.90: recall 0.714 (n sukses 364)
- Per agent P2 minimax-2-5-high Budget cap (step) ρ*=0.90: recall 0.850 (n sukses 379)
- Per agent P2 deepseek-3-2-high Budget cap (step) ρ*=0.95: recall 0.634 (n sukses 350)
- Per agent P2 glm-5-high Budget cap (step) ρ*=0.95: recall 0.849 (n sukses 364)
- Per agent P2 minimax-2-5-high Budget cap (step) ρ*=0.95: recall 0.892 (n sukses 379)
- Per agent P2 claude-4-5-haiku-high Budget cap (token) ρ*=0.90: recall 0.797 (n sukses 335)
- Per agent P2 deepseek-3-2-high Budget cap (token) ρ*=0.90: recall 0.591 (n sukses 350)
- Per agent P2 gemini-3-flash-high Budget cap (token) ρ*=0.90: recall 0.763 (n sukses 379)
- Per agent P2 gemini-3-pro-high Budget cap (token) ρ*=0.90: recall 0.839 (n sukses 353)
- Per agent P2 glm-5-high Budget cap (token) ρ*=0.90: recall 0.835 (n sukses 364)
- Per agent P2 claude-4-5-haiku-high Budget cap (token) ρ*=0.95: recall 0.901 (n sukses 335)
- Per agent P2 deepseek-3-2-high Budget cap (token) ρ*=0.95: recall 0.729 (n sukses 350)
- Per agent P2 gemini-3-flash-high Budget cap (token) ρ*=0.95: recall 0.871 (n sukses 379)
- Per agent P2 gemini-3-pro-high Budget cap (token) ρ*=0.95: recall 0.881 (n sukses 353)
- Per agent P2 glm-5-high Budget cap (token) ρ*=0.95: recall 0.885 (n sukses 364)
- Per agent P2 minimax-2-5-high Budget cap (token) ρ*=0.95: recall 0.918 (n sukses 379)
- Per agent P2 claude-4-5-haiku-high O-cost ρ*=0.90: recall 0.794 (n sukses 335)
- Per agent P2 deepseek-3-2-high O-cost ρ*=0.90: recall 0.586 (n sukses 350)
- Per agent P2 gemini-3-flash-high O-cost ρ*=0.90: recall 0.760 (n sukses 379)
- Per agent P2 gemini-3-pro-high O-cost ρ*=0.90: recall 0.839 (n sukses 353)
- Per agent P2 glm-5-high O-cost ρ*=0.90: recall 0.841 (n sukses 364)
- Per agent P2 claude-4-5-haiku-high O-cost ρ*=0.95: recall 0.893 (n sukses 335)
- Per agent P2 deepseek-3-2-high O-cost ρ*=0.95: recall 0.734 (n sukses 350)
- Per agent P2 gemini-3-flash-high O-cost ρ*=0.95: recall 0.892 (n sukses 379)
- Per agent P2 gemini-3-pro-high O-cost ρ*=0.95: recall 0.887 (n sukses 353)
- Per agent P2 glm-5-high O-cost ρ*=0.95: recall 0.896 (n sukses 364)
- Per agent P2 minimax-2-5-high O-cost ρ*=0.95: recall 0.916 (n sukses 379)

Dugaan penyebab ditulis di laporan task 03 (`results/LOG.md`).

## Catatan interpretasi (ditulis agent, 2026-11-23)

Angka diambil dari `metrics.csv` (failure precision, coverage) dan `diag_fold_auroc.csv` (AUROC per fold).

1. **Δ besar, tetapi hampir seluruhnya berasal dari informasi sisa biaya sebenarnya, bukan dari p_k.**
   - Di P2, Success Head hampir acak pada task yang tidak terlihat: AUROC p@0,5 per fold rata-rata 0,553 (sd 0,064; rentang 0,398–0,707). AUROC pooled 0,50.
   - Failure precision (a) 0,307 dan (b) 0,266, praktis sama dengan base rate gagal P2 (0,285).
   - Akibatnya O-cost (p_k / C_k) di P2 berperilaku hampir seperti oracle sisa biaya yang menghentikan run dengan sisa biaya terbesar.
   - Δ ≥ 3 pp terpenuhi jauh di atas ambang. Namun yang diukur adalah headroom informasi biaya sempurna; Δ tidak menunjukkan bahwa value rule dengan p dan ĉ hasil prediksi akan mengalahkan (b).
2. **Komponen yang dipelajari belum membawa sinyal yang dibutuhkan.**
   - ĉ (H2) di P2: MAE 832.841 token dan bias −555.570 token.
   - Stacking tidak menambah apa pun: b − a = −1,3 pp [−2,8, 0,6] di P2, ρ*=0,90.
3. **Baseline tanpa learning mengalahkan (a) dan (b) di P2.**
   - Pada ρ*=0,90: budget cap step 20,3% (recall 0,882) dan budget cap token 21,6% (recall 0,879), dibanding (a) 10,9% (recall 0,897) dan (b) 9,6% (recall 0,905).
4. **P1 jauh lebih baik karena task uji sudah terlihat saat training** (shortcut identitas task, sesuai peringatan D0).
   - AUROC p@0,5 per fold rata-rata 0,912, failure precision (a) 0,807.
   - Recall pooled P1 di ρ*=0,90 melebihi target (0,930–0,937). Calib P1 memakai 75 task yang tidak terlihat, sedangkan test memakai 425 task yang terlihat, sehingga p di test lebih percaya diri dibanding di calib.
5. **Recall O-cost dan budget cap per agent jauh di bawah target untuk agent mahal atau panjang** (P2, ρ*=0,90).
   - deepseek-3-2-high: O-cost 0,586, budget step 0,463.
   - claude-4-5-haiku-high: O-cost 0,794. gemini-3-flash-high: O-cost 0,760.
   - Dugaan penyebab: kalibrasi pooled lintas agent memakai ambang absolut pada skala biaya yang berbeda sampai 15× antar agent (EK6). Agent dengan biaya besar lebih sering dihentikan. Pooled recall O-cost P2 = 0,878, yaitu 2,2 pp di bawah target.
