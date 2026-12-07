# Gerbang E0 — `2026-11-23_gate_behcost`

Grup fitur model utama: `beh_`, `cost_`. Head: SuccessHead, StackedSuccessHead, CostHead H2. Kalibrasi stratified per agent (EK9), k_min = 3. Angka dari `metrics.csv`, `per_agent.csv`, `diag_fold_auroc.csv` run ini. Savings = % token (selisih dalam pp), CI bootstrap berpasangan per `instance_id` (1000×, EK14). Recall = fraksi run uji sukses yang tidak dihentikan, CI Clopper–Pearson 95%; recall agent minimum wajib (EK17).

Run uji yang dievaluasi (usable Success Head): P1 5,088, P2 5,983.

## Savings@ρ* dan recall

| Skema | ρ* | Aturan | Savings (%) | CI bootstrap | Recall pooled [CP 95%] | Recall agent minimum |
|---|---|---|---|---|---|---|
| P1 | 0.90 | (a) threshold | 14.8 | [12.8, 16.7] | 0.922 [0.913, 0.931] | 0.702 (deepseek-3-2-high) |
| P1 | 0.90 | (b) threshold + stacking | 15.2 | [13.2, 17.2] | 0.926 [0.917, 0.934] | 0.702 (deepseek-3-2-high) |
| P1 | 0.90 | O-cost (p/C) | 36.6 | [33.2, 39.9] | 0.933 [0.924, 0.941] | 0.695 (deepseek-3-2-high) |
| P1 | 0.90 | O-cost-only (C ≥ θ) | 35.3 | [31.9, 38.6] | 0.937 [0.929, 0.945] | 0.746 (deepseek-3-2-high) |
| P1 | 0.90 | O-outcome | 40.4 | [36.0, 44.5] | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) |
| P1 | 0.90 | Budget cap (step) | 15.1 | [13.2, 17.1] | 0.922 [0.912, 0.930] | 0.590 (deepseek-3-2-high) |
| P1 | 0.90 | Budget cap (token) | 13.5 | [11.6, 15.3] | 0.937 [0.928, 0.944] | 0.739 (deepseek-3-2-high) |
| P1 | 0.95 | (a) threshold | 8.3 | [6.7, 9.8] | 0.961 [0.954, 0.967] | 0.844 (deepseek-3-2-high) |
| P1 | 0.95 | (b) threshold + stacking | 8.5 | [7.0, 9.9] | 0.961 [0.954, 0.967] | 0.803 (deepseek-3-2-high) |
| P1 | 0.95 | O-cost (p/C) | 24.0 | [20.8, 27.1] | 0.969 [0.963, 0.975] | 0.871 (deepseek-3-2-high) |
| P1 | 0.95 | O-cost-only (C ≥ θ) | 22.6 | [19.4, 25.6] | 0.972 [0.966, 0.977] | 0.895 (deepseek-3-2-high) |
| P1 | 0.95 | O-outcome | 40.4 | [36.0, 44.5] | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) |
| P1 | 0.95 | Budget cap (step) | 8.3 | [6.8, 9.8] | 0.966 [0.959, 0.971] | 0.807 (deepseek-3-2-high) |
| P1 | 0.95 | Budget cap (token) | 7.8 | [6.2, 9.4] | 0.972 [0.966, 0.977] | 0.895 (deepseek-3-2-high) |
| P2 | 0.90 | (a) threshold | 18.8 | [16.6, 21.2] | 0.905 [0.896, 0.914] | 0.757 (deepseek-3-2-high) |
| P2 | 0.90 | (b) threshold + stacking | 18.3 | [16.0, 20.6] | 0.906 [0.897, 0.915] | 0.737 (deepseek-3-2-high) |
| P2 | 0.90 | O-cost (p/C) | 49.5 | [46.3, 52.6] | 0.875 [0.864, 0.884] | 0.574 (deepseek-3-2-high) |
| P2 | 0.90 | O-cost-only (C ≥ θ) | 49.5 | [46.3, 52.7] | 0.879 [0.869, 0.889] | 0.591 (deepseek-3-2-high) |
| P2 | 0.90 | O-outcome | 40.4 | [36.1, 44.7] | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) |
| P2 | 0.90 | Budget cap (step) | 20.3 | [18.4, 22.4] | 0.882 [0.872, 0.891] | 0.463 (deepseek-3-2-high) |
| P2 | 0.90 | Budget cap (token) | 21.6 | [19.5, 23.8] | 0.879 [0.869, 0.889] | 0.591 (deepseek-3-2-high) |
| P2 | 0.95 | (a) threshold | 10.5 | [8.7, 12.3] | 0.955 [0.949, 0.961] | 0.883 (deepseek-3-2-high) |
| P2 | 0.95 | (b) threshold + stacking | 10.4 | [8.6, 12.1] | 0.953 [0.947, 0.960] | 0.871 (deepseek-3-2-high) |
| P2 | 0.95 | O-cost (p/C) | 38.3 | [34.9, 41.6] | 0.924 [0.916, 0.932] | 0.703 (deepseek-3-2-high) |
| P2 | 0.95 | O-cost-only (C ≥ θ) | 38.3 | [34.9, 41.5] | 0.927 [0.919, 0.934] | 0.726 (deepseek-3-2-high) |
| P2 | 0.95 | O-outcome | 40.4 | [36.1, 44.7] | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) |
| P2 | 0.95 | Budget cap (step) | 14.0 | [12.3, 15.8] | 0.933 [0.925, 0.940] | 0.634 (deepseek-3-2-high) |
| P2 | 0.95 | Budget cap (token) | 15.0 | [13.1, 17.0] | 0.927 [0.919, 0.935] | 0.729 (deepseek-3-2-high) |

## Selisih savings (pp, CI 95% bootstrap berpasangan)

| Skema | ρ* | Δ1 = O-cost − (b) | Δ2 = O-cost − O-cost-only | (b) − budget token | (b) − (a) |
|---|---|---|---|---|---|
| P1 | 0.90 | 21.4 [19.4, 23.3] | 1.3 [0.7, 1.9] | 1.7 [0.9, 2.5] | 0.4 [-0.3, 1.2] |
| P1 | 0.95 | 15.5 [13.2, 17.6] | 1.4 [0.7, 2.1] | 0.7 [-0.4, 1.6] | 0.2 [-0.3, 0.7] |
| P2 | 0.90 | 31.3 [29.2, 33.5] | -0.0 [-0.7, 0.6] | -3.4 [-4.9, -2.0] | -0.5 [-1.1, 0.1] |
| P2 | 0.95 | 27.9 [25.4, 30.5] | -0.0 [-0.9, 0.9] | -4.7 [-6.1, -3.4] | -0.1 [-0.8, 0.5] |

**EK12 (P2, ρ* = 0,90), dihitung mekanis dari Δ1:** 31.3 pp [29.2, 33.5] → LANJUT ke X2/X1. EK12 berstatus USULAN; keputusan di tangan user.

## AUROC p (test, usable)

| Skema | Kolom | @25% per fold, mean (SD) | @50% per fold, mean (SD) | @75% per fold, mean (SD) | @50% pooled |
|---|---|---|---|---|---|
| P1 | p | 0.612 (0.037) | 0.658 (0.028) | 0.671 (0.031) | 0.630 |
| P1 | p_stack | 0.617 (0.041) | 0.661 (0.029) | 0.679 (0.030) | 0.636 |
| P2 | p | 0.595 (0.070) | 0.645 (0.065) | 0.655 (0.065) | 0.631 |
| P2 | p_stack | 0.600 (0.074) | 0.648 (0.065) | 0.655 (0.062) | 0.634 |

Per fold = rata-rata AUROC dihitung di dalam tiap fold (12 fold P1, 60 fold P2). Pooled = semua fold digabung (dipengaruhi pergeseran level p antar fold).

## Per agent, P2, ρ* = 0,90

| Agent | (a) threshold sav / rec | (b) threshold + stacking sav / rec | O-cost (p/C) sav / rec | O-cost-only (C ≥ θ) sav / rec | Budget cap (token) sav / rec |
|---|---|---|---|---|---|
| claude-4-5-haiku-high | 26.8 / 0.821 | 26.1 / 0.836 | 60.3 / 0.773 | 58.8 / 0.797 | 25.5 / 0.797 |
| claude-4-5-opus-high | 21.3 / 0.945 | 21.0 / 0.940 | 26.3 / 0.971 | 23.4 / 0.977 | 5.9 / 0.977 |
| claude-4-5-sonnet-high | 10.0 / 0.938 | 9.7 / 0.947 | 24.1 / 0.947 | 23.9 / 0.952 | 7.2 / 0.952 |
| claude-4-6-opus | 21.8 / 0.958 | 24.0 / 0.950 | 31.6 / 0.971 | 28.1 / 0.981 | 7.0 / 0.981 |
| deepseek-3-2-high | 24.6 / 0.757 | 26.1 / 0.737 | 75.7 / 0.574 | 75.3 / 0.591 | 35.3 / 0.591 |
| gemini-3-flash-high | 7.5 / 0.910 | 8.3 / 0.902 | 45.0 / 0.805 | 51.9 / 0.763 | 18.4 / 0.763 |
| gemini-3-pro-high | 20.7 / 0.864 | 17.9 / 0.884 | 48.3 / 0.844 | 50.1 / 0.836 | 23.1 / 0.839 |
| glm-5-high | 14.0 / 0.920 | 11.7 / 0.931 | 58.9 / 0.832 | 58.6 / 0.838 | 28.5 / 0.835 |
| gpt-5-2-high | 22.7 / 0.923 | 18.9 / 0.926 | 26.4 / 0.970 | 22.3 / 0.981 | 7.0 / 0.981 |
| gpt-5-mini | 9.2 / 0.982 | 6.6 / 0.989 | 3.5 / 1.000 | 3.5 / 1.000 | 0.3 / 1.000 |
| kimi-k2-5-high | 14.6 / 0.941 | 14.0 / 0.952 | 35.9 / 0.929 | 33.3 / 0.944 | 14.9 / 0.944 |
| minimax-2-5-high | 23.7 / 0.902 | 23.9 / 0.887 | 51.8 / 0.884 | 50.3 / 0.897 | 26.5 / 0.897 |

## Diagnostik lain (bukan hasil deployable)

| Skema | Item | Metrik | Nilai |
|---|---|---|---|
| P1 | c_hat | mae_tok | 782,790 |
| P1 | c_hat | bias_tok | -371,408 |
| P1 | a | ausc | 0.185 |
| P1 | b | ausc | 0.194 |
| P1 | ocost | ausc | 0.416 |
| P1 | ocost_only | ausc | 0.416 |
| P1 | budget_step | ausc | 0.169 |
| P1 | budget_token | ausc | 0.175 |
| P2 | c_hat | mae_tok | 820,464 |
| P2 | c_hat | bias_tok | -392,507 |
| P2 | a | ausc | 0.178 |
| P2 | b | ausc | 0.181 |
| P2 | ocost | ausc | 0.414 |
| P2 | ocost_only | ausc | 0.420 |
| P2 | budget_step | ausc | 0.173 |
| P2 | budget_token | ausc | 0.179 |

Matched-recall savings (θ dipilih di test, satu θ per skema):

| Skema | ρ* | (a) threshold | (b) threshold + stacking | O-cost (p/C) | O-cost-only (C ≥ θ) |
|---|---|---|---|---|---|
| P1 | 0.90 | 18.6 | 20.1 | 44.6 | 44.6 |
| P1 | 0.95 | 10.3 | 10.5 | 32.0 | 31.9 |
| P2 | 0.90 | 18.3 | 17.9 | 44.2 | 45.0 |
| P2 | 0.95 | 10.6 | 10.9 | 31.0 | 31.8 |

## Recall pooled jauh dari target (selisih > 3 pp)

- P1 Budget cap (token) ρ*=0.90: recall 0.937
- P1 O-cost (p/C) ρ*=0.90: recall 0.933
- P1 O-cost-only (C ≥ θ) ρ*=0.90: recall 0.937

Recall per agent ada di `per_agent.csv`; minimumnya di tabel utama (EK17).
