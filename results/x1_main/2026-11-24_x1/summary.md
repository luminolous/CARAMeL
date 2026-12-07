# X1: hasil utama — `2026-11-24_x1`

Head: SuccessHead p, CostHead H3 (EK13 final, pilihan user), p' = StackedSuccessHead di-stack pada ĉ H3 (cross-fitting EK11, 5-fold GroupKFold per task di dalam train). Fitur `beh_` + `cost_` (EK7). Semua head dilatih di run ini. Kalibrasi stratified per agent (EK9), k_min = 3.

Savings = % token. (i) parameter dikalibrasi di calib per fold (deployable); CI: bootstrap berpasangan per `instance_id` (1000×), parameter tetap. (ii) dan (iii) **diagnostik**: satu ambang per skema, dipilih di test (recall pooled ≥ target, paling agresif); CI bootstrap dengan ambang dipilih ulang di tiap resample, resample sama antar aturan. AUSC: recall 0,80–1,00, dibagi 0,20, dari kurva eksak (semua nilai kritis run sukses). Recall agent minimum wajib dilaporkan, bukan syarat (EK17). O-outcome dan rule-based tidak punya parameter, jadi (ii) dan (iii) tidak terdefinisi.

Status keputusan yang dipakai: EK7, EK8, EK12, EK13, EK17 DIKONFIRMASI; EK3–EK6, EK9–EK11, EK14, EK16 USULAN (penyesuaian EK10 disetujui user lewat chat). Head H3 dipilih user setelah membaca angka test P2 dari X2, jadi angka test H3 bisa optimistis.

- P1: 5,092 run uji, 4 dikeluarkan (tidak usable untuk Success Head), 5,088 dievaluasi.
- P2: 5,989 run uji, 6 dikeluarkan (tidak usable untuk Success Head), 5,983 dievaluasi.
- Waktu model stage: 52 menit, median 40 s per fold.

## P1: tiga cara evaluasi

| Aturan | ρ* | (i) Savings@ρ* [CI] | Recall pooled | Recall agent min | (ii) Matched-recall [CI] | Recall pooled | Recall agent min | (iii) AUSC [CI] |
|---|---|---|---|---|---|---|---|---|
| (a) threshold p | 0.90 | 14.8 [12.8, 16.7] | 0.922 | 0.702 (deepseek-3-2-high) | 18.6 [16.3, 21.2] | 0.900 | 0.597 (deepseek-3-2-high) | 18.5 [16.7, 20.4] |
| (a) threshold p | 0.95 | 8.3 [6.7, 9.8] | 0.961 | 0.844 (deepseek-3-2-high) | 10.3 [8.5, 12.0] | 0.950 | 0.827 (deepseek-3-2-high) | 18.5 [16.7, 20.4] |
| (b) threshold p' | 0.90 | 15.7 [13.6, 17.7] | 0.925 | 0.698 (deepseek-3-2-high) | 20.1 [18.1, 22.1] | 0.900 | 0.569 (deepseek-3-2-high) | 19.0 [17.3, 20.9] |
| (b) threshold p' | 0.95 | 8.4 [6.9, 9.9] | 0.963 | 0.807 (deepseek-3-2-high) | 10.3 [8.6, 12.7] | 0.950 | 0.739 (deepseek-3-2-high) | 19.0 [17.3, 20.9] |
| (c) p/ĉ < τ | 0.90 | 21.0 [18.4, 23.5] | 0.921 | 0.766 (deepseek-3-2-high) | 23.8 [21.7, 26.3] | 0.900 | 0.740 (gemini-3-flash-high) | 23.0 [21.1, 25.2] |
| (c) p/ĉ < τ | 0.95 | 11.7 [9.8, 13.9] | 0.961 | 0.878 (deepseek-3-2-high) | 14.2 [12.2, 16.5] | 0.950 | 0.851 (gemini-3-flash-high) | 23.0 [21.1, 25.2] |
| (d) p'/ĉ < τ | 0.90 | 21.2 [18.7, 23.7] | 0.921 | 0.763 (deepseek-3-2-high) | 23.7 [21.7, 26.4] | 0.900 | 0.724 (gemini-3-flash-high) | 23.1 [21.2, 25.3] |
| (d) p'/ĉ < τ | 0.95 | 12.0 [10.0, 14.2] | 0.961 | 0.873 (gemini-3-flash-high) | 14.4 [12.4, 16.8] | 0.950 | 0.861 (gemini-3-flash-high) | 23.1 [21.2, 25.3] |
| cost-only H3 (ĉ ≥ θ) | 0.90 | 19.3 [16.9, 21.7] | 0.925 | 0.783 (gemini-3-flash-high) | 23.4 [21.0, 25.8] | 0.900 | 0.731 (gemini-3-flash-high) | 22.2 [20.3, 24.4] |
| cost-only H3 (ĉ ≥ θ) | 0.95 | 11.1 [9.1, 13.4] | 0.962 | 0.879 (gemini-3-flash-high) | 13.4 [11.4, 15.4] | 0.950 | 0.833 (gemini-3-flash-high) | 22.2 [20.3, 24.4] |
| O-cost (p/C < τ) | 0.90 | 36.6 [33.2, 39.9] | 0.933 | 0.695 (deepseek-3-2-high) | 44.6 [41.8, 47.4] | 0.900 | 0.668 (deepseek-3-2-high) | 41.6 [39.2, 44.1] |
| O-cost (p/C < τ) | 0.95 | 24.0 [20.8, 27.1] | 0.969 | 0.871 (deepseek-3-2-high) | 32.0 [29.0, 34.7] | 0.950 | 0.820 (deepseek-3-2-high) | 41.6 [39.2, 44.1] |
| O-cost-only (C ≥ θ) | 0.90 | 35.3 [31.9, 38.6] | 0.937 | 0.746 (deepseek-3-2-high) | 44.6 [41.8, 47.5] | 0.900 | 0.685 (deepseek-3-2-high) | 41.6 [39.2, 44.0] |
| O-cost-only (C ≥ θ) | 0.95 | 22.6 [19.4, 25.6] | 0.972 | 0.895 (deepseek-3-2-high) | 31.9 [28.9, 34.7] | 0.950 | 0.831 (deepseek-3-2-high) | 41.6 [39.2, 44.0] |
| O-outcome | 0.90 | 40.4 [36.0, 44.5] | 1.000 | 1.000 (claude-4-5-haiku-high) | – | – | – | – |
| O-outcome | 0.95 | 40.4 [36.0, 44.5] | 1.000 | 1.000 (claude-4-5-haiku-high) | – | – | – | – |
| budget token | 0.90 | 13.5 [11.6, 15.3] | 0.937 | 0.739 (deepseek-3-2-high) | 18.1 [16.1, 20.3] | 0.900 | 0.681 (deepseek-3-2-high) | 17.5 [15.7, 19.2] |
| budget token | 0.95 | 7.8 [6.2, 9.4] | 0.972 | 0.895 (deepseek-3-2-high) | 11.6 [9.9, 13.2] | 0.950 | 0.831 (deepseek-3-2-high) | 17.5 [15.7, 19.2] |
| budget step | 0.90 | 15.1 [13.2, 17.1] | 0.922 | 0.590 (deepseek-3-2-high) | 17.2 [15.4, 19.4] | 0.903 | 0.590 (deepseek-3-2-high) | 16.9 [15.2, 18.8] |
| budget step | 0.95 | 8.3 [6.8, 9.8] | 0.966 | 0.807 (deepseek-3-2-high) | 11.7 [9.6, 13.3] | 0.951 | 0.749 (deepseek-3-2-high) | 16.9 [15.2, 18.8] |
| rule-based | 0.90 | 85.9 [84.8, 87.0] | 0.204 | 0.041 (deepseek-3-2-high) | – | – | – | – |
| rule-based | 0.95 | 85.9 [84.8, 87.0] | 0.204 | 0.041 (deepseek-3-2-high) | – | – | – | – |

## P2: tiga cara evaluasi

| Aturan | ρ* | (i) Savings@ρ* [CI] | Recall pooled | Recall agent min | (ii) Matched-recall [CI] | Recall pooled | Recall agent min | (iii) AUSC [CI] |
|---|---|---|---|---|---|---|---|---|
| (a) threshold p | 0.90 | 18.8 [16.6, 21.2] | 0.905 | 0.757 (deepseek-3-2-high) | 18.3 [16.1, 20.6] | 0.900 | 0.800 (deepseek-3-2-high) | 17.8 [16.2, 19.7] |
| (a) threshold p | 0.95 | 10.5 [8.7, 12.3] | 0.955 | 0.883 (deepseek-3-2-high) | 10.6 [8.9, 12.4] | 0.950 | 0.889 (deepseek-3-2-high) | 17.8 [16.2, 19.7] |
| (b) threshold p' | 0.90 | 18.3 [16.1, 20.6] | 0.909 | 0.746 (deepseek-3-2-high) | 19.0 [17.1, 21.3] | 0.900 | 0.777 (deepseek-3-2-high) | 18.8 [17.1, 20.6] |
| (b) threshold p' | 0.95 | 10.4 [8.7, 12.3] | 0.956 | 0.889 (deepseek-3-2-high) | 11.0 [9.4, 13.0] | 0.950 | 0.890 (claude-4-5-haiku-high) | 18.8 [17.1, 20.6] |
| (c) p/ĉ < τ | 0.90 | 27.8 [25.2, 30.4] | 0.881 | 0.631 (deepseek-3-2-high) | 23.5 [21.5, 25.9] | 0.900 | 0.749 (deepseek-3-2-high) | 22.7 [21.0, 25.0] |
| (c) p/ĉ < τ | 0.95 | 18.0 [15.8, 20.5] | 0.937 | 0.774 (deepseek-3-2-high) | 14.4 [12.4, 16.3] | 0.950 | 0.886 (deepseek-3-2-high) | 22.7 [21.0, 25.0] |
| (d) p'/ĉ < τ | 0.90 | 27.9 [25.3, 30.6] | 0.881 | 0.640 (deepseek-3-2-high) | 23.6 [21.7, 26.1] | 0.900 | 0.763 (deepseek-3-2-high) | 22.8 [21.1, 25.1] |
| (d) p'/ĉ < τ | 0.95 | 17.7 [15.4, 20.0] | 0.940 | 0.791 (deepseek-3-2-high) | 14.1 [12.4, 16.2] | 0.950 | 0.883 (deepseek-3-2-high) | 22.8 [21.1, 25.1] |
| cost-only H3 (ĉ ≥ θ) | 0.90 | 24.1 [21.7, 26.7] | 0.896 | 0.683 (deepseek-3-2-high) | 22.1 [20.3, 24.8] | 0.900 | 0.786 (gemini-3-flash-high) | 21.5 [19.8, 23.5] |
| cost-only H3 (ĉ ≥ θ) | 0.95 | 13.5 [11.6, 15.7] | 0.949 | 0.866 (deepseek-3-2-high) | 12.5 [10.7, 14.7] | 0.950 | 0.871 (gemini-3-flash-high) | 21.5 [19.8, 23.5] |
| O-cost (p/C < τ) | 0.90 | 49.5 [46.3, 52.6] | 0.875 | 0.574 (deepseek-3-2-high) | 44.2 [41.5, 47.2] | 0.900 | 0.680 (deepseek-3-2-high) | 41.4 [38.9, 44.0] |
| O-cost (p/C < τ) | 0.95 | 38.3 [34.9, 41.6] | 0.924 | 0.703 (deepseek-3-2-high) | 31.0 [28.3, 34.2] | 0.950 | 0.840 (deepseek-3-2-high) | 41.4 [38.9, 44.0] |
| O-cost-only (C ≥ θ) | 0.90 | 49.5 [46.3, 52.7] | 0.879 | 0.591 (deepseek-3-2-high) | 45.0 [42.3, 48.0] | 0.900 | 0.683 (deepseek-3-2-high) | 42.0 [39.7, 44.6] |
| O-cost-only (C ≥ θ) | 0.95 | 38.3 [34.9, 41.5] | 0.927 | 0.726 (deepseek-3-2-high) | 31.8 [29.2, 34.9] | 0.950 | 0.829 (deepseek-3-2-high) | 42.0 [39.7, 44.6] |
| O-outcome | 0.90 | 40.4 [36.1, 44.7] | 1.000 | 1.000 (claude-4-5-haiku-high) | – | – | – | – |
| O-outcome | 0.95 | 40.4 [36.1, 44.7] | 1.000 | 1.000 (claude-4-5-haiku-high) | – | – | – | – |
| budget token | 0.90 | 21.6 [19.5, 23.8] | 0.879 | 0.591 (deepseek-3-2-high) | 18.6 [16.4, 20.7] | 0.900 | 0.680 (deepseek-3-2-high) | 17.9 [16.2, 19.7] |
| budget token | 0.95 | 15.0 [13.1, 17.0] | 0.927 | 0.729 (deepseek-3-2-high) | 11.7 [10.2, 13.6] | 0.950 | 0.829 (deepseek-3-2-high) | 17.9 [16.2, 19.7] |
| budget step | 0.90 | 20.3 [18.4, 22.4] | 0.882 | 0.463 (deepseek-3-2-high) | 17.8 [15.8, 19.9] | 0.903 | 0.603 (deepseek-3-2-high) | 17.4 [15.7, 19.2] |
| budget step | 0.95 | 14.0 [12.3, 15.8] | 0.933 | 0.634 (deepseek-3-2-high) | 11.5 [9.4, 13.4] | 0.950 | 0.766 (deepseek-3-2-high) | 17.4 [15.7, 19.2] |
| rule-based | 0.90 | 86.4 [85.4, 87.4] | 0.207 | 0.040 (deepseek-3-2-high) | – | – | – | – |
| rule-based | 0.95 | 86.4 [85.4, 87.4] | 0.207 | 0.040 (deepseek-3-2-high) | – | – | – | – |

## Gain (pp, CI 95% bootstrap berpasangan)

| Skema | Pasangan | (i) kalibrasi 0.90 | (i) kalibrasi 0.95 | (ii) matched-recall 0.90 | (ii) matched-recall 0.95 | (iii) AUSC |
|---|---|---|---|---|---|---|
| P1 | d − b | 5.4 [3.0, 7.8] | 3.6 [1.4, 5.6] | 3.5 [1.4, 6.3] | 4.1 [1.6, 6.5] | 4.1 [2.2, 6.2] |
| P1 | d − cost-only | 1.9 [1.1, 2.6] | 0.9 [0.0, 1.8] | 0.3 [-0.2, 1.4] | 1.1 [0.3, 2.1] | 0.9 [0.6, 1.3] |
| P1 | c − a | 6.2 [3.6, 8.5] | 3.4 [1.2, 5.5] | 5.3 [2.4, 8.1] | 3.9 [1.6, 6.4] | 4.5 [2.4, 6.6] |
| P1 | b − a | 0.9 [0.2, 1.8] | 0.1 [-0.6, 0.7] | 1.6 [0.1, 2.8] | -0.0 [-0.9, 1.5] | 0.5 [-0.1, 1.1] |
| P1 | d − budget token | 7.7 [5.6, 9.9] | 4.2 [2.3, 6.1] | 5.6 [3.5, 8.1] | 2.8 [1.0, 5.1] | 5.6 [3.9, 7.5] |
| P1 | O-cost − O-cost-only | 1.3 [0.7, 1.9] | 1.4 [0.7, 2.1] | 0.0 [-0.5, 0.4] | 0.1 [-0.7, 0.9] | 0.0 [-0.1, 0.1] |
| P1 | O-cost − b | 20.8 [18.8, 22.8] | 15.6 [13.4, 17.7] | 24.5 [22.6, 26.3] | 21.7 [19.3, 23.6] | 22.6 [21.3, 24.0] |
| P1 | O-cost − d | 15.4 [12.3, 18.3] | 12.0 [9.1, 14.6] | 20.9 [18.1, 23.3] | 17.6 [14.9, 20.2] | 18.5 [16.4, 20.5] |
| P2 | d − b | 9.6 [7.4, 11.7] | 7.2 [5.3, 9.1] | 4.6 [2.5, 6.7] | 3.1 [1.1, 5.0] | 4.1 [2.5, 5.8] |
| P2 | d − cost-only | 3.8 [2.8, 4.9] | 4.1 [2.9, 5.4] | 1.5 [0.4, 2.3] | 1.6 [0.4, 2.7] | 1.4 [0.8, 2.0] |
| P2 | c − a | 9.0 [6.9, 11.2] | 7.6 [5.5, 9.6] | 5.1 [3.2, 7.5] | 3.7 [1.8, 5.7] | 4.9 [3.2, 6.6] |
| P2 | b − a | -0.4 [-1.1, 0.3] | -0.1 [-0.8, 0.6] | 0.7 [-0.3, 1.8] | 0.4 [-0.4, 1.5] | 0.9 [0.4, 1.4] |
| P2 | d − budget token | 6.3 [4.0, 8.6] | 2.6 [0.6, 4.7] | 5.1 [2.9, 7.2] | 2.4 [0.4, 4.3] | 4.9 [3.1, 6.7] |
| P2 | O-cost − O-cost-only | -0.0 [-0.7, 0.6] | -0.0 [-0.9, 0.9] | -0.8 [-1.4, -0.1] | -0.8 [-1.7, 0.3] | -0.6 [-0.9, -0.2] |
| P2 | O-cost − b | 31.2 [29.0, 33.4] | 27.8 [25.4, 30.4] | 25.2 [23.0, 27.7] | 20.0 [17.9, 22.5] | 22.6 [21.0, 24.5] |
| P2 | O-cost − d | 21.6 [18.7, 24.5] | 20.6 [17.6, 23.5] | 20.5 [18.2, 23.3] | 17.0 [14.4, 19.8] | 18.6 [16.5, 20.7] |

Pada (i) kedua aturan bisa berakhir di recall empiris yang berbeda, jadi gain (i) mencampur nilai aturan dengan selisih recall. (ii) menyamakan recall pooled (≥ target), (iii) merangkum seluruh rentang.

## Tabel 1: metrik pendukung (i)

| Skema | Aturan | ρ* | Savings token | Recall [CP 95%] | Recall agent min | Failure precision | Coverage gagal | Coverage semua | Step saved | USD saved (caching) |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | (a) threshold p | 0.90 | 14.8 | 0.922 [0.913, 0.931] | 0.702 (deepseek-3-2-high) | 50.4 | 19.5 | 11.2 | 5.7 | 9.3 |
| P1 | (a) threshold p | 0.95 | 8.3 | 0.961 [0.954, 0.967] | 0.844 (deepseek-3-2-high) | 53.4 | 11.2 | 6.0 | 2.8 | 4.3 |
| P1 | (b) threshold p' | 0.90 | 15.7 | 0.925 [0.916, 0.933] | 0.698 (deepseek-3-2-high) | 53.0 | 21.0 | 11.4 | 6.0 | 9.5 |
| P1 | (b) threshold p' | 0.95 | 8.4 | 0.963 [0.956, 0.969] | 0.807 (deepseek-3-2-high) | 56.3 | 11.9 | 6.1 | 2.9 | 4.2 |
| P1 | (c) p/ĉ < τ | 0.90 | 21.0 | 0.921 [0.912, 0.930] | 0.766 (deepseek-3-2-high) | 47.9 | 17.9 | 10.8 | 11.7 | 13.7 |
| P1 | (c) p/ĉ < τ | 0.95 | 11.7 | 0.961 [0.955, 0.967] | 0.878 (deepseek-3-2-high) | 50.9 | 9.9 | 5.6 | 6.2 | 7.3 |
| P1 | (d) p'/ĉ < τ | 0.90 | 21.2 | 0.921 [0.912, 0.929] | 0.763 (deepseek-3-2-high) | 48.2 | 18.3 | 10.9 | 11.8 | 14.0 |
| P1 | (d) p'/ĉ < τ | 0.95 | 12.0 | 0.961 [0.955, 0.967] | 0.873 (gemini-3-flash-high) | 51.7 | 10.3 | 5.7 | 6.2 | 7.4 |
| P1 | cost-only H3 (ĉ ≥ θ) | 0.90 | 19.3 | 0.925 [0.916, 0.933] | 0.783 (gemini-3-flash-high) | 46.2 | 16.0 | 10.0 | 11.1 | 12.7 |
| P1 | cost-only H3 (ĉ ≥ θ) | 0.95 | 11.1 | 0.962 [0.956, 0.968] | 0.879 (gemini-3-flash-high) | 51.3 | 9.8 | 5.5 | 6.1 | 7.4 |
| P1 | O-cost (p/C < τ) | 0.90 | 36.6 | 0.933 [0.924, 0.941] | 0.695 (deepseek-3-2-high) | 54.6 | 20.1 | 10.6 | 22.7 | 24.1 |
| P1 | O-cost (p/C < τ) | 0.95 | 24.0 | 0.969 [0.963, 0.975] | 0.871 (deepseek-3-2-high) | 60.4 | 11.6 | 5.5 | 13.6 | 15.0 |
| P1 | O-cost-only (C ≥ θ) | 0.90 | 35.3 | 0.937 [0.929, 0.945] | 0.746 (deepseek-3-2-high) | 54.9 | 18.9 | 9.9 | 21.7 | 23.2 |
| P1 | O-cost-only (C ≥ θ) | 0.95 | 22.6 | 0.972 [0.966, 0.977] | 0.895 (deepseek-3-2-high) | 59.8 | 10.4 | 5.0 | 12.7 | 14.1 |
| P1 | O-outcome | 0.90 | 40.4 | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) | 100.0 | 100.0 | 28.8 | 32.5 | 36.4 |
| P1 | O-outcome | 0.95 | 40.4 | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) | 100.0 | 100.0 | 28.8 | 32.5 | 36.4 |
| P1 | budget token | 0.90 | 13.5 | 0.937 [0.928, 0.944] | 0.739 (deepseek-3-2-high) | 54.6 | 18.9 | 10.0 | 4.8 | 7.0 |
| P1 | budget token | 0.95 | 7.8 | 0.972 [0.966, 0.977] | 0.895 (deepseek-3-2-high) | 59.2 | 10.1 | 4.9 | 2.6 | 3.8 |
| P1 | budget step | 0.90 | 15.1 | 0.922 [0.912, 0.930] | 0.590 (deepseek-3-2-high) | 49.2 | 18.8 | 11.0 | 6.5 | 7.6 |
| P1 | budget step | 0.95 | 8.3 | 0.966 [0.959, 0.971] | 0.807 (deepseek-3-2-high) | 53.2 | 9.6 | 5.2 | 3.3 | 3.9 |
| P1 | rule-based | 0.90 | 85.9 | 0.204 [0.191, 0.218] | 0.041 (deepseek-3-2-high) | 30.6 | 86.9 | 81.7 | 68.9 | 71.7 |
| P1 | rule-based | 0.95 | 85.9 | 0.204 [0.191, 0.218] | 0.041 (deepseek-3-2-high) | 30.6 | 86.9 | 81.7 | 68.9 | 71.7 |
| P2 | (a) threshold p | 0.90 | 18.8 | 0.905 [0.896, 0.914] | 0.757 (deepseek-3-2-high) | 49.6 | 23.4 | 13.5 | 8.3 | 13.9 |
| P2 | (a) threshold p | 0.95 | 10.5 | 0.955 [0.949, 0.961] | 0.883 (deepseek-3-2-high) | 54.3 | 13.3 | 7.0 | 4.2 | 7.8 |
| P2 | (b) threshold p' | 0.90 | 18.3 | 0.909 [0.900, 0.918] | 0.746 (deepseek-3-2-high) | 48.3 | 21.3 | 12.6 | 8.0 | 13.1 |
| P2 | (b) threshold p' | 0.95 | 10.4 | 0.956 [0.949, 0.962] | 0.889 (deepseek-3-2-high) | 52.8 | 12.3 | 6.7 | 4.1 | 7.5 |
| P2 | (c) p/ĉ < τ | 0.90 | 27.8 | 0.881 [0.871, 0.891] | 0.631 (deepseek-3-2-high) | 45.4 | 24.7 | 15.5 | 16.0 | 18.9 |
| P2 | (c) p/ĉ < τ | 0.95 | 18.0 | 0.937 [0.929, 0.944] | 0.774 (deepseek-3-2-high) | 51.2 | 16.6 | 9.2 | 9.5 | 11.5 |
| P2 | (d) p'/ĉ < τ | 0.90 | 27.9 | 0.881 [0.870, 0.890] | 0.640 (deepseek-3-2-high) | 44.9 | 24.4 | 15.5 | 16.1 | 19.1 |
| P2 | (d) p'/ĉ < τ | 0.95 | 17.7 | 0.940 [0.932, 0.947] | 0.791 (deepseek-3-2-high) | 50.8 | 15.5 | 8.7 | 9.2 | 11.3 |
| P2 | cost-only H3 (ĉ ≥ θ) | 0.90 | 24.1 | 0.896 [0.886, 0.905] | 0.683 (deepseek-3-2-high) | 42.7 | 19.4 | 13.0 | 14.5 | 16.3 |
| P2 | cost-only H3 (ĉ ≥ θ) | 0.95 | 13.5 | 0.949 [0.942, 0.955] | 0.866 (deepseek-3-2-high) | 47.0 | 11.4 | 6.9 | 7.6 | 8.6 |
| P2 | O-cost (p/C < τ) | 0.90 | 49.5 | 0.875 [0.864, 0.884] | 0.574 (deepseek-3-2-high) | 48.4 | 29.4 | 17.3 | 32.5 | 35.3 |
| P2 | O-cost (p/C < τ) | 0.95 | 38.3 | 0.924 [0.916, 0.932] | 0.703 (deepseek-3-2-high) | 52.6 | 21.0 | 11.4 | 23.5 | 26.4 |
| P2 | O-cost-only (C ≥ θ) | 0.90 | 49.5 | 0.879 [0.869, 0.889] | 0.591 (deepseek-3-2-high) | 49.2 | 29.4 | 17.0 | 32.7 | 35.1 |
| P2 | O-cost-only (C ≥ θ) | 0.95 | 38.3 | 0.927 [0.919, 0.934] | 0.726 (deepseek-3-2-high) | 52.9 | 20.6 | 11.1 | 23.8 | 25.6 |
| P2 | O-outcome | 0.90 | 40.4 | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) | 100.0 | 100.0 | 28.5 | 32.5 | 36.7 |
| P2 | O-outcome | 0.95 | 40.4 | 1.000 [0.999, 1.000] | 1.000 (claude-4-5-haiku-high) | 100.0 | 100.0 | 28.5 | 32.5 | 36.7 |
| P2 | budget token | 0.90 | 21.6 | 0.879 [0.869, 0.889] | 0.591 (deepseek-3-2-high) | 49.1 | 29.2 | 17.0 | 8.4 | 12.1 |
| P2 | budget token | 0.95 | 15.0 | 0.927 [0.919, 0.935] | 0.729 (deepseek-3-2-high) | 52.8 | 20.5 | 11.0 | 5.5 | 8.0 |
| P2 | budget step | 0.90 | 20.3 | 0.882 [0.872, 0.891] | 0.463 (deepseek-3-2-high) | 44.5 | 23.7 | 15.2 | 9.0 | 10.3 |
| P2 | budget step | 0.95 | 14.0 | 0.933 [0.925, 0.940] | 0.634 (deepseek-3-2-high) | 50.6 | 17.2 | 9.7 | 5.9 | 6.9 |
| P2 | rule-based | 0.90 | 86.4 | 0.207 [0.195, 0.219] | 0.040 (deepseek-3-2-high) | 30.4 | 87.0 | 81.5 | 69.4 | 72.5 |
| P2 | rule-based | 0.95 | 86.4 | 0.207 [0.195, 0.219] | 0.040 (deepseek-3-2-high) | 30.4 | 87.0 | 81.5 | 69.4 | 72.5 |

## Per agent, P2, ρ* = 0,90 (kalibrasi)

| Agent | (b) savings | (b) recall | (d) savings | (d) recall | Recall < 0,87 |
|---|---|---|---|---|---|
| claude-4-5-haiku-high | 26.2 | 0.845 | 33.1 | 0.830 | b, d |
| claude-4-5-opus-high | 20.0 | 0.940 | 9.0 | 0.979 | – |
| claude-4-5-sonnet-high | 8.7 | 0.952 | 15.3 | 0.930 | – |
| claude-4-6-opus | 21.9 | 0.958 | 15.5 | 0.976 | – |
| deepseek-3-2-high | 26.4 | 0.746 | 49.1 | 0.640 | b, d |
| gemini-3-flash-high | 8.5 | 0.902 | 23.5 | 0.815 | d |
| gemini-3-pro-high | 18.8 | 0.881 | 23.4 | 0.847 | d |
| glm-5-high | 12.0 | 0.929 | 32.5 | 0.865 | d |
| gpt-5-2-high | 18.4 | 0.934 | 30.3 | 0.874 | – |
| gpt-5-mini | 5.6 | 0.986 | 33.3 | 0.890 | – |
| kimi-k2-5-high | 14.3 | 0.949 | 17.9 | 0.938 | – |
| minimax-2-5-high | 24.8 | 0.894 | 15.9 | 0.963 | – |

Macro (rata-rata antar agent): `savings_tok_macro`, `recall_macro` di `metrics.csv` (EK16). Keterbatasan: recall rendah pada agent tertentu (deepseek-3-2-high) adalah kegagalan transfer kalibrasi ke agent baru (EK17).

## AUROC p dan p' (test, rata-rata per fold)

| Skema | Kolom | @25% | @50% | @75% |
|---|---|---|---|---|
| P1 | p | 0.612 | 0.658 | 0.671 |
| P1 | p_stack | 0.618 | 0.661 | 0.680 |
| P2 | p | 0.595 | 0.645 | 0.655 |
| P2 | p_stack | 0.597 | 0.649 | 0.659 |

Figure 1: `fig1_P2.png` (utama), `fig1_P1.png` (lampiran); data di `curves.parquet`.

## RQ1: d − b pada tiga cara

| Skema | Cara | d − b (pp) [CI] | Tanda (CI 95%) |
|---|---|---|---|
| P1 | (i) kalibrasi 0.90 | 5.4 [3.0, 7.8] | positif |
| P1 | (i) kalibrasi 0.95 | 3.6 [1.4, 5.6] | positif |
| P1 | (ii) matched-recall 0.90 | 3.5 [1.4, 6.3] | positif |
| P1 | (ii) matched-recall 0.95 | 4.1 [1.6, 6.5] | positif |
| P1 | (iii) AUSC | 4.1 [2.2, 6.2] | positif |
| P2 | (i) kalibrasi 0.90 | 9.6 [7.4, 11.7] | positif |
| P2 | (i) kalibrasi 0.95 | 7.2 [5.3, 9.1] | positif |
| P2 | (ii) matched-recall 0.90 | 4.6 [2.5, 6.7] | positif |
| P2 | (ii) matched-recall 0.95 | 3.1 [1.1, 5.0] | positif |
| P2 | (iii) AUSC | 4.1 [2.5, 5.8] | positif |

- **P1: kesimpulan SAMA di ketiga cara** ((i) kalibrasi: positif; (ii) matched-recall: positif; (iii) AUSC: positif).
- **P2: kesimpulan SAMA di ketiga cara** ((i) kalibrasi: positif; (ii) matched-recall: positif; (iii) AUSC: positif).


## Jawaban RQ1 dan RQ2 (ditulis manual 2026-11-24 dari tabel di atas)

**RQ1.** d − b positif dengan CI yang tidak memuat 0 pada ketiga cara, kedua ρ*, dan kedua skema. Di P2: (i) 9,6 [7,4, 11,7] pp @0,90 dan 7,2 [5,3, 9,1] @0,95; (ii) 4,6 [2,5, 6,7] dan 3,1 [1,1, 5,0]; (iii) 4,1 [2,5, 5,8]. Di P1: (i) 5,4 dan 3,6; (ii) 3,5 dan 4,1; (iii) 4,1 (semua CI > 0). **Arah kesimpulan sama di ketiga cara; besarnya tidak.** Di P2, (i) kira-kira dua kali (ii) karena recall empiris (d) lebih rendah dari (b): 0,881 vs 0,909 @0,90 dan 0,940 vs 0,956 @0,95. Pada (d) @0,90 target 0,90 tidak tercapai (CP [0,870, 0,890]). Angka yang adil untuk RQ1 adalah (ii) dan (iii), sekitar 3–5 pp.

**Dari mana gain itu.** (c) ≈ (d) dan b − a ≈ 0 (P2 (ii): 0,7 dan 0,4 pp, CI memuat 0; AUSC 0,9 [0,4, 1,4]), jadi stacking hampir tidak menambah; gain berasal dari memakai ĉ di aturan. d − cost-only H3 di P2 hanya 1,5 [0,4, 2,3] @0,90, 1,6 [0,4, 2,7] @0,95, 1,4 [0,8, 2,0] AUSC: cost-only H3 tanpa p mencapai sekitar setengah (@0,95) sampai dua pertiga (@0,90, AUSC) dari d − b; p menambah sisanya, kecil tetapi CI > 0. d − budget token di P2 positif pada (ii): 5,1 [2,9, 7,2] @0,90, 2,4 [0,4, 4,3] @0,95.

**RQ2.** Gap ke oracle besar: O-cost − d di P2 = 20,5 pp @0,90 (ii), 17,0 @0,95, 18,6 AUSC; (d) menutup sekitar 15–18% dari jarak O-cost − b pada (ii)/(iii) (31% dan 26% pada (i), yang tidak menyamakan recall). O-cost − O-cost-only di P2 ≈ 0 pada (i) dan sedikit negatif pada (ii)/(iii) (−0,8 [−1,4, −0,1] @0,90; −0,6 [−0,9, −0,2] AUSC): p tidak menambah di atas biaya sebenarnya. Ini konsisten dengan kualitas ĉ sebagai pembatas utama, tetapi O-cost memakai p yang lemah (AUROC 0,60–0,66), jadi p yang lebih baik tidak diuji. O-cost dan O-cost-only mengungguli O-outcome di sebagian titik karena menghentikan run sukses yang mahal (recall < 1).

**Kegagalan per agent (EK17, keterbatasan transfer kalibrasi).** Di P2 @0,90 (i), recall < 0,87 pada 5 agent untuk (d) (deepseek 0,640, gemini-3-flash 0,815, haiku 0,830, gemini-3-pro 0,847, glm-5 0,865) dan 2 agent untuk (b) (deepseek 0,746, haiku 0,845). Dari 9,6 pp d − b pooled (i), 3,8 pp berasal dari deepseek (recall turun 0,746 → 0,640), 2,4 dari glm-5, 1,8 dari gemini-3-flash; opus-4-5, opus-4-6, dan minimax justru negatif. Pada (ii) @0,90 recall agent minimum (d) 0,763 dan (b) 0,777.

## Keterbatasan

- H3 dipilih setelah angka test P2 X2 dilihat (EK13). Cek: d − b dengan head lain, memakai prediksi X2 dan p' gate (stack H2), `diag_head_sensitivity.csv`. P2: H1 5,6 / 2,1 / 4,2, H2 5,2 / 2,0 / 3,7, H3 6,0 / 3,3 / 4,9, H4 5,5 / 2,3 / 4,1 pp (matched 0,90 / 0,95 / AUSC; semua CI > 0). P1: positif untuk semua head, kecuali H2 @0,90 yang CI-nya memuat 0 (2,0 [−0,5, 4,6]). Jadi tanda d − b tidak bergantung pada pilihan H3, tetapi besarnya paling tinggi di H3. Angka H3 di cek ini berbeda dari tabel RQ1 karena (b) di sana di-stack pada H3.
- CI bootstrap tidak memuat variasi pelatihan model dan kalibrasi (parameter tetap di (i); seed tunggal). (ii) dan (iii) memilih satu ambang di test dan bukan hasil deployable.
- Rule-based menyala di 81% run (recall 0,207) sehingga tidak layak sebagai pembanding pada target recall ini.
