# Diagnostik gerbang E0 — `2026-11-23_diag`

Sumber angka:
- bagian 1: `part1_fold_auroc.csv`;
- bagian 2: `part2_calib_vs_test.csv`, `part2_task_overlap.csv`, `part2_importance_top15.csv`;
- bagian 3: `part3_rules.csv`.

Prediksi gate dari `x0_gate/2026-11-23_gate`. Bagian 1 melatih ulang Success Head di semua 60 fold P2 (±40 menit). Ronde `all|tuned` identik dengan model gate (cek determinisme: AUROC fold `P2:gpt-5-mini:t0` sama, 0,5628).

## 1. Success Head P2: AUROC p @50% (test, 60 fold)

| Varian | n fitur | Mean | SD | Min–maks | Selisih vs (i) tuned | Fold lebih baik dari (i) | Mean AUROC calib | Median best_iter | SD p@50% (test) |
|---|---|---|---|---|---|---|---|---|---|
| (i) semua grup, tuned (= gate) | 129 | 0,553 | 0,064 | 0,398–0,707 | – | – | 0,539 | 7 | 0,036 |
| (i) semua grup, default EK10 | 129 | 0,507 | 0,058 | 0,395–0,662 | −0,046 | 21/60 | 0,524 | 3 | 0,039 |
| (ii) tanpa task_ | 97 | 0,645 | 0,060 | 0,496–0,778 | +0,092 | 53/60 | 0,656 | 115 | 0,097 |
| (iii) tanpa task_ dan txt_ | 65 | 0,645 | 0,065 | 0,468–0,765 | +0,092 | 50/60 | 0,668 | 119,5 | 0,093 |
| (iv) beh_ + cost_, tuned | 65 | 0,645 | 0,065 | 0,468–0,765 | +0,092 | 50/60 | 0,668 | 119,5 | 0,093 |
| (iv) beh_ + cost_, default EK10 | 65 | 0,635 | 0,062 | 0,463–0,762 | +0,082 | 50/60 | 0,662 | 61,5 | 0,094 |
| (v) logreg, 6 fitur | 6 | 0,665 | 0,061 | 0,532–0,779 | +0,112 | 54/60 | 0,640 | – | 0,046 |

(iii) dan (iv) adalah set fitur yang sama (grup utama hanya beh_, cost_, txt_, task_); hasilnya identik.

## 2. Cek bug (model gate, P2)

- **AUROC calib vs test @50%** (mean per fold): calib 0,539 (SD 0,067), test 0,553 (SD 0,064).
  - Calib P2 = agent yang terlihat di train pada task yang tidak ada di train. Di 60/60 fold, overlap task calib–train = 0, overlap task test–train = 0, dan himpunan agent calib = agent train.
- **Distribusi p di test @50%:**
  - SD per fold rata-rata 0,036 (median 0,021, rentang 0,006–0,105).
  - Kuantil 5% dan 95% rata-rata 0,655 dan 0,767.
- **Feature importance (gain) Success Head gate:**
  - `P2:claude-4-5-sonnet-high:t0` (14 pohon): 15 fitur teratas semuanya `task_svd_*`, total gain 67%.
  - `P2:gpt-5-mini:t0` (46 pohon): 15 fitur teratas semuanya `task_svd_*`, total gain 66%.

## 3. Aturan tambahan dari prediksi gate (ρ* = 0,90, k_min = 3, kalibrasi stratified)

| Skema | Aturan | Savings (%) | Recall pooled [CP 95%] | Recall agent minimum | Failure precision |
|---|---|---|---|---|---|
| P2 | (a) threshold | 10,9 | 0,897 [0,887, 0,906] | 0,860 (claude-4-5-haiku-high) | 0,307 |
| P2 | (b) threshold + stacking | 9,6 | 0,905 [0,896, 0,914] | 0,869 (claude-4-5-haiku-high) | 0,266 |
| P2 | cost-only, ĉ ≥ θ | 12,6 | 0,936 [0,928, 0,943] | 0,851 (deepseek-3-2-high) | 0,384 |
| P2 | rasio, p < τ·ĉ/c | 10,9 | 0,918 [0,910, 0,926] | 0,694 (gemini-3-pro-high) | 0,263 |
| P2 | O-cost, p/C | 49,6 | 0,878 [0,868, 0,888] | 0,586 (deepseek-3-2-high) | 0,491 |
| P2 | O-cost-only, C ≥ θ | 49,5 | 0,879 [0,869, 0,889] | 0,591 (deepseek-3-2-high) | 0,492 |
| P2 | O-rasio, p < τ·C/c | 45,4 | 0,877 [0,867, 0,887] | 0,546 (deepseek-3-2-high) | 0,450 |
| P2 | budget step | 20,3 | 0,882 [0,872, 0,891] | 0,463 (deepseek-3-2-high) | 0,445 |
| P2 | budget token | 21,6 | 0,879 [0,869, 0,889] | 0,591 (deepseek-3-2-high) | 0,491 |
| P1 | (a) threshold | 33,9 | 0,933 [0,924, 0,941] | 0,870 (gemini-3-flash-high) | 0,807 |
| P1 | (b) threshold + stacking | 33,3 | 0,930 [0,921, 0,938] | 0,820 (gemini-3-flash-high) | 0,797 |
| P1 | cost-only, ĉ ≥ θ | 32,5 | 0,894 [0,884, 0,904] | 0,787 (gemini-3-pro-high) | 0,526 |
| P1 | rasio, p < τ·ĉ/c | 33,2 | 0,889 [0,879, 0,899] | 0,645 (gemini-3-pro-high) | 0,591 |
| P1 | O-cost, p/C | 41,7 | 0,934 [0,926, 0,942] | 0,746 (deepseek-3-2-high) | 0,667 |
| P1 | O-cost-only, C ≥ θ | 35,3 | 0,937 [0,929, 0,945] | 0,746 (deepseek-3-2-high) | 0,549 |
| P1 | O-rasio, p < τ·C/c | 39,9 | 0,927 [0,919, 0,936] | 0,719 (deepseek-3-2-high) | 0,621 |
| P1 | budget step | 15,1 | 0,922 [0,912, 0,930] | 0,590 (deepseek-3-2-high) | 0,492 |
| P1 | budget token | 13,5 | 0,937 [0,928, 0,944] | 0,739 (deepseek-3-2-high) | 0,546 |

CI savings tidak dihitung di diagnostik ini.

## Temuan

1. Di P2, membuang grup `task_` menaikkan AUROC p@50% rata-rata dari 0,553 ke 0,645 (lebih baik di 53 dari 60 fold). Logistic regression 6 fitur memberi 0,665 (lebih baik di 54 dari 60 fold).
2. Model gate berhenti di median 7 ronde, 15 fitur teratasnya semuanya `task_svd_*`, dan SD p@50% di test rata-rata 0,036. Tanpa `task_`, median ronde naik ke 115.
3. AUROC model gate di calib P2 (0,539) setara dengan di test (0,553). Calib tidak berbagi task dengan train di 60 dari 60 fold, jadi angka rendah ini tidak hanya muncul di role test.
4. Penyesuaian EK10 menaikkan AUROC (i) dari 0,507 ke 0,553 dan (iv) dari 0,635 ke 0,645.
5. Di P2 pada ρ* = 0,90, O-cost-only (49,5%) praktis sama dengan O-cost (49,6%), sedangkan cost-only dengan ĉ prediksi memberi 12,6% (recall 0,936), di bawah budget cap step (20,3%) dan token (21,6%).
