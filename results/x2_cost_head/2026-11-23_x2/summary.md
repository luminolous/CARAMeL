# X2: Remaining-Cost Head — `2026-11-23_x2`

Head biaya H1 (Tweedie), H2 (log1p + smearing), H3 (target relatif), H4 (quantile, ĉ = median), B1 (rata-rata per k), B2 (α·c_k), B3 (regresi linear pada `cost_`), semua dengan `beh_` + `cost_` (EK7 direvisi), ditambah H2_task dan H3_task (`beh_` + `cost_` + `task_`, SVD teks task di-fit per fold pada train). p dan p_stack untuk (d) dipakai ulang dari `x0_gate/2026-11-23_gate_behcost` (fitur sama; p_stack di-stack pada ĉ H2, jadi (d) dengan head lain memakai p_stack yang sama dan hanya mengganti ĉ). Kalibrasi stratified per agent, k_min = 3. Savings = % token, CI bootstrap berpasangan per `instance_id` (1000×). Recall = fraksi run uji sukses (usable) yang tidak dihentikan; recall agent minimum wajib (EK17). MAE/bias ĉ: baris test `usable_for_cost_head`, skala token, rata-rata per baris (step).

Aturan cost-only: absolut ĉ_k ≥ θ; relatif ĉ_k / c_k ≥ θ; ternormalisasi ĉ_k / tok_in₁ ≥ θ (tok_in₁ = `tokens_in` step 1 run itu). Oracle O-cost-only: aturan yang sama dengan C_k (sisa biaya sebenarnya) menggantikan ĉ_k.

Cek reproduksi: ĉ H2 di run ini vs ĉ H2 gate, selisih relatif maksimum 0.00e+00 di semua fold.

Waktu model stage: 3.36 jam total, median 159 s per fold.

## P1: Savings, recall, kualitas ĉ

| Head | Aturan | Sav@0,90 [CI] | Recall pooled | Recall agent min | Sav@0,95 [CI] | Recall pooled | Recall agent min | MAE ĉ (tok) | Bias ĉ (tok) |
|---|---|---|---|---|---|---|---|---|---|
| H1 | cost-only absolut ĉ ≥ θ | 16.9 [14.7, 19.4] | 0.932 | 0.814 (deepseek-3-2-high) | 9.6 [7.7, 11.6] | 0.964 | 0.881 (deepseek-3-2-high) | 771,918 | -347,751 |
| H1 | cost-only relatif ĉ/c_k ≥ θ | 12.3 [10.9, 13.7] | 0.910 | 0.551 (gemini-3-flash-high) | 5.6 [4.7, 6.5] | 0.957 | 0.721 (gemini-3-flash-high) | 771,918 | -347,751 |
| H1 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 17.2 [15.2, 19.5] | 0.900 | 0.746 (gemini-3-flash-high) | 10.5 [8.8, 12.2] | 0.942 | 0.836 (gemini-3-flash-high) | 771,918 | -347,751 |
| H1 | (d) p_stack/ĉ < τ | 18.5 [16.2, 21.0] | 0.925 | 0.766 (deepseek-3-2-high) | 10.4 [8.5, 12.5] | 0.964 | 0.885 (deepseek-3-2-high) | 771,918 | -347,751 |
| H2 | cost-only absolut ĉ ≥ θ | 15.8 [13.5, 18.1] | 0.931 | 0.824 (gemini-3-flash-high) | 8.9 [7.0, 10.9] | 0.967 | 0.912 (deepseek-3-2-high) | 782,606 | -371,274 |
| H2 | cost-only relatif ĉ/c_k ≥ θ | 13.3 [11.9, 14.6] | 0.914 | 0.604 (gemini-3-flash-high) | 6.7 [5.6, 7.8] | 0.956 | 0.715 (gemini-3-flash-high) | 782,606 | -371,274 |
| H2 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 17.2 [15.0, 19.5] | 0.902 | 0.780 (gemini-3-flash-high) | 10.9 [9.1, 12.6] | 0.945 | 0.851 (gemini-3-flash-high) | 782,606 | -371,274 |
| H2 | (d) p_stack/ĉ < τ | 17.4 [15.1, 19.9] | 0.929 | 0.803 (deepseek-3-2-high) | 9.6 [7.8, 11.5] | 0.966 | 0.885 (deepseek-3-2-high) | 782,606 | -371,274 |
| H3 | cost-only absolut ĉ ≥ θ | 19.3 [16.9, 21.7] | 0.925 | 0.783 (gemini-3-flash-high) | 11.1 [9.1, 13.4] | 0.962 | 0.879 (gemini-3-flash-high) | 782,886 | -321,667 |
| H3 | cost-only relatif ĉ/c_k ≥ θ | 13.7 [12.3, 15.1] | 0.915 | 0.607 (gemini-3-flash-high) | 6.6 [5.7, 7.5] | 0.956 | 0.715 (gemini-3-flash-high) | 782,886 | -321,667 |
| H3 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 20.7 [18.5, 22.9] | 0.889 | 0.703 (gemini-3-flash-high) | 12.7 [10.8, 14.5] | 0.943 | 0.830 (gemini-3-flash-high) | 782,886 | -321,667 |
| H3 | (d) p_stack/ĉ < τ | 20.9 [18.4, 23.4] | 0.922 | 0.766 (deepseek-3-2-high) | 12.1 [10.1, 14.3] | 0.961 | 0.876 (gemini-3-flash-high) | 782,886 | -321,667 |
| H4 | cost-only absolut ĉ ≥ θ | 15.2 [13.0, 17.5] | 0.940 | 0.820 (deepseek-3-2-high) | 9.2 [7.4, 11.2] | 0.972 | 0.892 (deepseek-3-2-high) | 788,872 | -540,629 |
| H4 | cost-only relatif ĉ/c_k ≥ θ | 11.1 [9.8, 12.5] | 0.928 | 0.645 (gemini-3-pro-high) | 3.5 [2.8, 4.3] | 0.974 | 0.824 (gemini-3-pro-high) | 788,872 | -540,629 |
| H4 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 17.0 [14.9, 19.3] | 0.905 | 0.781 (gemini-3-pro-high) | 9.7 [8.1, 11.5] | 0.953 | 0.888 (deepseek-3-2-high) | 788,872 | -540,629 |
| H4 | (d) p_stack/ĉ < τ | 16.5 [14.0, 19.0] | 0.935 | 0.783 (deepseek-3-2-high) | 9.7 [7.9, 11.8] | 0.968 | 0.878 (deepseek-3-2-high) | 788,872 | -540,629 |
| B1 | cost-only absolut ĉ ≥ θ | 15.1 [13.2, 17.0] | 0.922 | 0.590 (deepseek-3-2-high) | 7.7 [6.2, 9.2] | 0.971 | 0.868 (deepseek-3-2-high) | 919,399 | -406,936 |
| B1 | cost-only relatif ĉ/c_k ≥ θ | 8.9 [7.7, 10.2] | 0.878 | 0.609 (kimi-k2-5-high) | 3.8 [3.1, 4.5] | 0.938 | 0.649 (kimi-k2-5-high) | 919,399 | -406,936 |
| B1 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 14.3 [12.2, 16.4] | 0.898 | 0.620 (deepseek-3-2-high) | 8.2 [6.5, 9.8] | 0.957 | 0.803 (deepseek-3-2-high) | 919,399 | -406,936 |
| B1 | (d) p_stack/ĉ < τ | 15.8 [13.9, 17.8] | 0.922 | 0.583 (deepseek-3-2-high) | 9.4 [7.8, 11.0] | 0.961 | 0.773 (deepseek-3-2-high) | 919,399 | -406,936 |
| B2 | cost-only absolut ĉ ≥ θ | 13.5 [11.6, 15.3] | 0.937 | 0.739 (deepseek-3-2-high) | 7.8 [6.2, 9.4] | 0.972 | 0.895 (deepseek-3-2-high) | 1,639,495 | 389,216 |
| B2 | cost-only relatif ĉ/c_k ≥ θ | 0.0 [0.0, 0.0] | 1.000 | 1.000 (claude-4-5-haiku-high) | 0.0 [0.0, 0.0] | 1.000 | 1.000 (claude-4-5-haiku-high) | 1,639,495 | 389,216 |
| B2 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 13.9 [11.9, 15.9] | 0.924 | 0.708 (deepseek-3-2-high) | 8.6 [6.9, 10.2] | 0.958 | 0.864 (deepseek-3-2-high) | 1,639,495 | 389,216 |
| B2 | (d) p_stack/ĉ < τ | 14.0 [12.1, 15.8] | 0.936 | 0.732 (deepseek-3-2-high) | 8.0 [6.5, 9.6] | 0.970 | 0.871 (deepseek-3-2-high) | 1,639,495 | 389,216 |
| B3 | cost-only absolut ĉ ≥ θ | 20.1 [18.6, 21.6] | 0.859 | 0.475 (deepseek-3-2-high) | 13.0 [11.7, 14.4] | 0.918 | 0.678 (deepseek-3-2-high) | 19,740,956 | 18,462,876 |
| B3 | cost-only relatif ĉ/c_k ≥ θ | 11.3 [9.8, 12.8] | 0.855 | 0.546 (kimi-k2-5-high) | 6.4 [5.3, 7.7] | 0.918 | 0.679 (kimi-k2-5-high) | 19,740,956 | 18,462,876 |
| B3 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 18.6 [17.0, 20.0] | 0.839 | 0.436 (gpt-5-mini) | 11.5 [10.2, 12.9] | 0.904 | 0.645 (gpt-5-mini) | 19,740,956 | 18,462,876 |
| B3 | (d) p_stack/ĉ < τ | 20.5 [18.9, 22.1] | 0.868 | 0.475 (deepseek-3-2-high) | 13.2 [11.9, 14.6] | 0.921 | 0.593 (deepseek-3-2-high) | 19,740,956 | 18,462,876 |
| H2_task | cost-only absolut ĉ ≥ θ | 32.2 [27.7, 36.4] | 0.894 | 0.811 (gemini-3-pro-high) | 24.8 [20.3, 29.1] | 0.933 | 0.889 (gemini-3-flash-high) | 742,502 | -373,291 |
| H2_task | cost-only relatif ĉ/c_k ≥ θ | 26.5 [23.2, 29.4] | 0.883 | 0.721 (gemini-3-flash-high) | 20.1 [16.9, 23.0] | 0.922 | 0.811 (gemini-3-flash-high) | 742,502 | -373,291 |
| H2_task | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 29.8 [25.9, 33.8] | 0.873 | 0.757 (gemini-3-pro-high) | 22.8 [19.1, 26.7] | 0.913 | 0.841 (gemini-3-pro-high) | 742,502 | -373,291 |
| H2_task | (d) p_stack/ĉ < τ | 33.0 [28.4, 37.2] | 0.895 | 0.837 (deepseek-3-2-high) | 25.1 [20.7, 29.2] | 0.932 | 0.889 (glm-5-high) | 742,502 | -373,291 |
| H3_task | cost-only absolut ĉ ≥ θ | 34.5 [30.2, 38.2] | 0.894 | 0.803 (deepseek-3-2-high) | 24.0 [19.9, 27.9] | 0.938 | 0.892 (deepseek-3-2-high) | 731,251 | -315,541 |
| H3_task | cost-only relatif ĉ/c_k ≥ θ | 31.2 [27.9, 34.3] | 0.863 | 0.645 (gemini-3-pro-high) | 23.3 [20.0, 26.2] | 0.908 | 0.734 (gemini-3-flash-high) | 731,251 | -315,541 |
| H3_task | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 35.1 [31.0, 39.2] | 0.855 | 0.734 (gemini-3-flash-high) | 26.2 [22.2, 30.4] | 0.906 | 0.808 (gemini-3-flash-high) | 731,251 | -315,541 |
| H3_task | (d) p_stack/ĉ < τ | 34.8 [30.5, 38.6] | 0.892 | 0.773 (deepseek-3-2-high) | 23.1 [19.1, 26.7] | 0.945 | 0.892 (deepseek-3-2-high) | 731,251 | -315,541 |
| oracle | O-cost-only absolut ĉ ≥ θ | 35.3 [31.9, 38.6] | 0.937 | 0.746 (deepseek-3-2-high) | 22.6 [19.4, 25.6] | 0.972 | 0.895 (deepseek-3-2-high) | – | – |
| oracle | O-cost-only relatif ĉ/c_k ≥ θ | 34.4 [31.1, 37.4] | 0.926 | 0.688 (deepseek-3-2-high) | 23.5 [20.5, 26.5] | 0.962 | 0.871 (deepseek-3-2-high) | – | – |
| oracle | O-cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 34.9 [31.4, 38.2] | 0.925 | 0.715 (deepseek-3-2-high) | 24.8 [21.5, 27.9] | 0.958 | 0.868 (deepseek-3-2-high) | – | – |
| baseline | budget_token | 13.5 [11.6, 15.3] | 0.937 | 0.739 (deepseek-3-2-high) | 7.8 [6.2, 9.4] | 0.972 | 0.895 (deepseek-3-2-high) | – | – |
| baseline | budget_step | 15.1 [13.2, 17.1] | 0.922 | 0.590 (deepseek-3-2-high) | 8.3 [6.8, 9.8] | 0.966 | 0.807 (deepseek-3-2-high) | – | – |

## P2: Savings, recall, kualitas ĉ

| Head | Aturan | Sav@0,90 [CI] | Recall pooled | Recall agent min | Sav@0,95 [CI] | Recall pooled | Recall agent min | MAE ĉ (tok) | Bias ĉ (tok) |
|---|---|---|---|---|---|---|---|---|---|
| H1 | cost-only absolut ĉ ≥ θ | 20.9 [18.7, 23.2] | 0.907 | 0.689 (deepseek-3-2-high) | 10.9 [9.3, 12.4] | 0.957 | 0.800 (deepseek-3-2-high) | 806,764 | -386,222 |
| H1 | cost-only relatif ĉ/c_k ≥ θ | 8.9 [7.8, 10.1] | 0.931 | 0.662 (gemini-3-flash-high) | 3.7 [3.0, 4.4] | 0.968 | 0.810 (gemini-3-flash-high) | 806,764 | -386,222 |
| H1 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 17.0 [15.0, 19.1] | 0.896 | 0.777 (deepseek-3-2-high) | 9.9 [8.3, 11.6] | 0.939 | 0.851 (deepseek-3-2-high) | 806,764 | -386,222 |
| H1 | (d) p_stack/ĉ < τ | 24.8 [22.3, 27.4] | 0.897 | 0.669 (deepseek-3-2-high) | 15.0 [12.9, 17.1] | 0.947 | 0.791 (deepseek-3-2-high) | 806,764 | -386,222 |
| H2 | cost-only absolut ĉ ≥ θ | 20.9 [18.9, 23.0] | 0.903 | 0.729 (deepseek-3-2-high) | 11.0 [9.4, 12.7] | 0.957 | 0.880 (deepseek-3-2-high) | 820,300 | -392,328 |
| H2 | cost-only relatif ĉ/c_k ≥ θ | 11.2 [9.9, 12.3] | 0.922 | 0.617 (gemini-3-flash-high) | 5.1 [4.3, 5.8] | 0.963 | 0.781 (gemini-3-flash-high) | 820,300 | -392,328 |
| H2 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 18.2 [16.3, 20.3] | 0.888 | 0.702 (gemini-3-flash-high) | 10.5 [8.9, 12.1] | 0.935 | 0.839 (gemini-3-flash-high) | 820,300 | -392,328 |
| H2 | (d) p_stack/ĉ < τ | 24.7 [22.4, 27.3] | 0.894 | 0.677 (deepseek-3-2-high) | 14.0 [12.1, 16.0] | 0.948 | 0.831 (deepseek-3-2-high) | 820,300 | -392,328 |
| H3 | cost-only absolut ĉ ≥ θ | 24.1 [21.7, 26.7] | 0.896 | 0.683 (deepseek-3-2-high) | 13.5 [11.6, 15.7] | 0.949 | 0.866 (deepseek-3-2-high) | 820,921 | -344,844 |
| H3 | cost-only relatif ĉ/c_k ≥ θ | 13.0 [11.8, 14.1] | 0.911 | 0.609 (gemini-3-flash-high) | 5.5 [4.7, 6.4] | 0.961 | 0.781 (gemini-3-flash-high) | 820,921 | -344,844 |
| H3 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 22.0 [20.0, 24.2] | 0.882 | 0.706 (deepseek-3-2-high) | 12.5 [10.9, 14.2] | 0.935 | 0.823 (deepseek-3-2-high) | 820,921 | -344,844 |
| H3 | (d) p_stack/ĉ < τ | 28.0 [25.3, 30.7] | 0.880 | 0.643 (deepseek-3-2-high) | 17.4 [15.2, 19.8] | 0.939 | 0.800 (deepseek-3-2-high) | 820,921 | -344,844 |
| H4 | cost-only absolut ĉ ≥ θ | 20.1 [18.0, 22.3] | 0.912 | 0.760 (deepseek-3-2-high) | 10.2 [8.6, 11.9] | 0.962 | 0.871 (deepseek-3-2-high) | 828,066 | -580,463 |
| H4 | cost-only relatif ĉ/c_k ≥ θ | 9.7 [8.6, 10.8] | 0.935 | 0.652 (gemini-3-flash-high) | 3.9 [3.3, 4.7] | 0.968 | 0.810 (gemini-3-flash-high) | 828,066 | -580,463 |
| H4 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 18.6 [16.5, 20.6] | 0.887 | 0.760 (gemini-3-flash-high) | 9.9 [8.2, 11.5] | 0.942 | 0.877 (deepseek-3-2-high) | 828,066 | -580,463 |
| H4 | (d) p_stack/ĉ < τ | 24.4 [21.7, 27.0] | 0.899 | 0.706 (deepseek-3-2-high) | 14.1 [12.1, 16.3] | 0.951 | 0.851 (deepseek-3-2-high) | 828,066 | -580,463 |
| B1 | cost-only absolut ĉ ≥ θ | 20.1 [18.1, 22.2] | 0.884 | 0.463 (deepseek-3-2-high) | 13.6 [12.0, 15.4] | 0.936 | 0.646 (deepseek-3-2-high) | 955,336 | -425,612 |
| B1 | cost-only relatif ĉ/c_k ≥ θ | 7.3 [6.2, 8.4] | 0.898 | 0.624 (kimi-k2-5-high) | 3.5 [2.8, 4.2] | 0.941 | 0.684 (kimi-k2-5-high) | 955,336 | -425,612 |
| B1 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 15.7 [13.8, 17.8] | 0.884 | 0.623 (deepseek-3-2-high) | 10.4 [8.8, 12.1] | 0.934 | 0.751 (deepseek-3-2-high) | 955,336 | -425,612 |
| B1 | (d) p_stack/ĉ < τ | 22.6 [20.3, 24.7] | 0.879 | 0.503 (deepseek-3-2-high) | 15.3 [13.5, 17.2] | 0.925 | 0.654 (deepseek-3-2-high) | 955,336 | -425,612 |
| B2 | cost-only absolut ĉ ≥ θ | 21.6 [19.5, 23.8] | 0.879 | 0.591 (deepseek-3-2-high) | 15.0 [13.1, 17.0] | 0.927 | 0.729 (deepseek-3-2-high) | 1,700,671 | 404,310 |
| B2 | cost-only relatif ĉ/c_k ≥ θ | 0.0 [0.0, 0.0] | 1.000 | 1.000 (claude-4-5-haiku-high) | 0.0 [0.0, 0.0] | 1.000 | 1.000 (claude-4-5-haiku-high) | 1,700,671 | 404,310 |
| B2 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 19.6 [17.5, 21.7] | 0.880 | 0.626 (deepseek-3-2-high) | 13.2 [11.4, 15.0] | 0.930 | 0.749 (deepseek-3-2-high) | 1,700,671 | 404,310 |
| B2 | (d) p_stack/ĉ < τ | 22.6 [20.4, 24.8] | 0.876 | 0.574 (deepseek-3-2-high) | 15.8 [13.9, 17.8] | 0.924 | 0.714 (deepseek-3-2-high) | 1,700,671 | 404,310 |
| B3 | cost-only absolut ĉ ≥ θ | 23.9 [22.4, 25.5] | 0.831 | 0.449 (deepseek-3-2-high) | 16.5 [15.1, 18.0] | 0.895 | 0.589 (deepseek-3-2-high) | 3,462,988,356,641 | 3,462,988,053,935 |
| B3 | cost-only relatif ĉ/c_k ≥ θ | 7.4 [6.4, 8.6] | 0.895 | 0.636 (kimi-k2-5-high) | 3.9 [3.1, 4.7] | 0.946 | 0.766 (kimi-k2-5-high) | 3,462,988,356,641 | 3,462,988,053,935 |
| B3 | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 19.5 [18.0, 21.0] | 0.826 | 0.420 (gpt-5-mini) | 13.7 [12.5, 15.0] | 0.882 | 0.584 (gpt-5-mini) | 3,462,988,356,641 | 3,462,988,053,935 |
| B3 | (d) p_stack/ĉ < τ | 25.6 [23.6, 27.6] | 0.856 | 0.454 (deepseek-3-2-high) | 18.0 [16.3, 19.9] | 0.907 | 0.543 (deepseek-3-2-high) | 3,462,988,356,641 | 3,462,988,053,935 |
| H2_task | cost-only absolut ĉ ≥ θ | 13.0 [11.1, 15.0] | 0.932 | 0.846 (deepseek-3-2-high) | 6.1 [4.8, 7.6] | 0.972 | 0.926 (gpt-5-2-high) | 836,924 | -543,003 |
| H2_task | cost-only relatif ĉ/c_k ≥ θ | 9.9 [8.6, 11.4] | 0.916 | 0.751 (gemini-3-pro-high) | 4.0 [3.1, 4.8] | 0.963 | 0.895 (gemini-3-pro-high) | 836,924 | -543,003 |
| H2_task | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 12.4 [10.6, 14.3] | 0.910 | 0.783 (gpt-5-2-high) | 6.5 [5.1, 8.0] | 0.956 | 0.879 (kimi-k2-5-high) | 836,924 | -543,003 |
| H2_task | (d) p_stack/ĉ < τ | 18.5 [16.1, 20.9] | 0.918 | 0.806 (deepseek-3-2-high) | 9.9 [8.2, 11.7] | 0.960 | 0.883 (deepseek-3-2-high) | 836,924 | -543,003 |
| H3_task | cost-only absolut ĉ ≥ θ | 21.8 [19.3, 24.5] | 0.908 | 0.709 (deepseek-3-2-high) | 12.4 [10.3, 14.7] | 0.956 | 0.846 (deepseek-3-2-high) | 815,646 | -444,283 |
| H3_task | cost-only relatif ĉ/c_k ≥ θ | 11.9 [10.4, 13.6] | 0.919 | 0.737 (gemini-3-pro-high) | 4.8 [3.8, 5.8] | 0.966 | 0.878 (gemini-3-pro-high) | 815,646 | -444,283 |
| H3_task | cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 18.0 [16.2, 19.8] | 0.898 | 0.746 (deepseek-3-2-high) | 10.0 [8.5, 11.4] | 0.949 | 0.843 (deepseek-3-2-high) | 815,646 | -444,283 |
| H3_task | (d) p_stack/ĉ < τ | 25.3 [22.5, 28.3] | 0.896 | 0.660 (deepseek-3-2-high) | 16.0 [13.4, 18.6] | 0.948 | 0.794 (deepseek-3-2-high) | 815,646 | -444,283 |
| oracle | O-cost-only absolut ĉ ≥ θ | 49.5 [46.3, 52.7] | 0.879 | 0.591 (deepseek-3-2-high) | 38.3 [34.9, 41.5] | 0.927 | 0.726 (deepseek-3-2-high) | – | – |
| oracle | O-cost-only relatif ĉ/c_k ≥ θ | 45.2 [42.1, 48.2] | 0.879 | 0.566 (deepseek-3-2-high) | 33.2 [29.9, 36.2] | 0.931 | 0.717 (deepseek-3-2-high) | – | – |
| oracle | O-cost-only ternormalisasi ĉ/tok_in₁ ≥ θ | 44.9 [41.5, 48.0] | 0.881 | 0.629 (deepseek-3-2-high) | 33.3 [30.1, 36.6] | 0.930 | 0.749 (deepseek-3-2-high) | – | – |
| baseline | budget_token | 21.6 [19.5, 23.8] | 0.879 | 0.591 (deepseek-3-2-high) | 15.0 [13.1, 17.0] | 0.927 | 0.729 (deepseek-3-2-high) | – | – |
| baseline | budget_step | 20.3 [18.4, 22.4] | 0.882 | 0.463 (deepseek-3-2-high) | 14.0 [12.3, 15.8] | 0.933 | 0.634 (deepseek-3-2-high) | – | – |

## Kualitas prediksi ĉ (test, usable_for_cost_head)

| Skema | Head | MAE (tok) | Bias (tok) | Spearman ρ | MAE / MAE(B1) | MAE q0,25 | MAE q0,50 | MAE q0,75 | Bias q0,25 | Bias q0,50 | Bias q0,75 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | H1 | 771,918 | -347,751 | 0.558 | 0.840 | 680,805 | 547,878 | 390,507 | -150,922 | 4,306 | 194,906 |
| P1 | H2 | 782,606 | -371,274 | 0.556 | 0.851 | 674,907 | 564,088 | 390,817 | -162,512 | 7,237 | 169,596 |
| P1 | H3 | 782,886 | -321,667 | 0.572 | 0.852 | 670,592 | 573,718 | 405,638 | -144,127 | 40,908 | 200,129 |
| P1 | H4 | 788,872 | -540,629 | 0.561 | 0.858 | 666,092 | 518,915 | 316,983 | -365,971 | -164,890 | 47,851 |
| P1 | B1 | 919,399 | -406,936 | -0.079 | 1.000 | 752,373 | 559,801 | 473,069 | -413,409 | -98,850 | 363,909 |
| P1 | B2 | 1,639,495 | 389,216 | 0.044 | 1.783 | 831,617 | 128,847 | 1,173,962 | -831,615 | -56,672 | 1,173,962 |
| P1 | B3 | 19,740,956 | 18,462,876 | 0.049 | 21.472 | 812,588 | 733,553 | 42,993,129 | -146,320 | 148,700 | 42,784,288 |
| P1 | H2_task | 742,502 | -373,291 | 0.618 | 0.808 | 660,620 | 552,034 | 357,911 | -153,395 | -50,640 | 98,076 |
| P1 | H3_task | 731,251 | -315,541 | 0.642 | 0.795 | 655,440 | 553,108 | 362,916 | -114,920 | -420 | 130,012 |
| P2 | H1 | 806,764 | -386,222 | 0.545 | 0.844 | 704,209 | 560,351 | 393,310 | -182,819 | -17,083 | 191,578 |
| P2 | H2 | 820,300 | -392,328 | 0.543 | 0.859 | 701,595 | 589,442 | 406,811 | -170,345 | 3,962 | 176,462 |
| P2 | H3 | 820,921 | -344,844 | 0.555 | 0.859 | 697,037 | 598,887 | 422,562 | -158,100 | 43,097 | 204,748 |
| P2 | H4 | 828,066 | -580,463 | 0.549 | 0.867 | 694,734 | 538,142 | 327,334 | -388,105 | -182,619 | 38,929 |
| P2 | B1 | 955,336 | -425,612 | -0.062 | 1.000 | 775,054 | 575,377 | 490,271 | -430,006 | -101,689 | 377,886 |
| P2 | B2 | 1,700,671 | 404,310 | 0.052 | 1.780 | 854,504 | 133,684 | 1,208,761 | -854,500 | -57,613 | 1,208,761 |
| P2 | B3 | 3,462,988,356,641 | 3,462,988,053,935 | 0.114 | 3624891.013 | 105,940,185,101 | 107,174,066,911 | 13,313,876,229,112 | 105,939,928,161 | 107,173,927,144 | 13,313,876,181,167 |
| P2 | H2_task | 836,924 | -543,003 | 0.517 | 0.876 | 725,179 | 590,011 | 367,185 | -273,221 | -141,456 | 49,217 |
| P2 | H3_task | 815,646 | -444,283 | 0.551 | 0.854 | 707,201 | 578,956 | 367,885 | -245,791 | -68,395 | 125,805 |

Coverage interval 80% H4 (q0,1–q0,9), target 0,80: P1 0.616, P2 0.612. Per agent (min–max): P1 0.347–0.745, P2 0.341–0.743 (`quality_per_agent.csv`).

MAE dan bias per agent: `quality_per_agent.csv`. Kurva bias per fraksi trajektori: `fig_bias_curve.png`, `bias_curve.csv`. MAE vs Savings@0,90 P2: `fig_mae_vs_savings_P2.png`.

## Pemilihan head untuk X1 (EK13 direvisi): validasi internal P2

Per fold P2, 20% `instance_id` dari run `train` disisihkan; head dilatih ulang pada 80% sisanya (teks task dan kategori langka juga di-fit ulang di 80%). Aturan cost-only dikalibrasi dan dievaluasi pada baris validasi yang sama (sesuai task 04), sehingga recall pooled ≈ ρ* menurut konstruksi; yang membedakan head adalah savings dan recall agent minimum. Savings = rata-rata savings per fold (60 fold); recall dari gabungan outcome semua fold (run yang sama bisa muncul di beberapa fold). Syarat: recall agent minimum ≥ 0.85; seri = selisih ≤ 0.1 pp, diputus dengan MAE validasi.

| Head | Savings@0.90 rata-rata fold (SD) | Recall pooled | Recall agent min | MAE validasi (tok) | Memenuhi syarat |
|---|---|---|---|---|---|
| H3_task | 26.0 (2.8) | 0.901 | 0.583 (deepseek-3-2-high) | 798,439 | tidak |
| H4 | 25.4 (2.9) | 0.901 | 0.561 (deepseek-3-2-high) | 795,263 | tidak |
| H1 | 25.3 (3.5) | 0.901 | 0.553 (deepseek-3-2-high) | 776,687 | tidak |
| H3 | 24.9 (2.6) | 0.901 | 0.600 (deepseek-3-2-high) | 800,907 | tidak |
| H2 | 24.5 (2.8) | 0.901 | 0.569 (deepseek-3-2-high) | 786,469 | tidak |
| H2_task | 21.6 (2.7) | 0.901 | 0.506 (deepseek-3-2-high) | 806,623 | tidak |
| B2 | 19.5 (2.1) | 0.901 | 0.679 (deepseek-3-2-high) | 1,765,060 | tidak |
| B1 | 18.4 (1.5) | 0.907 | 0.636 (deepseek-3-2-high) | 977,864 | tidak |
| B3 | 15.5 (1.5) | 0.900 | 0.657 (gemini-3-flash-high) | 182,656,747,784 | tidak |

**Pilihan mekanis EK13:** tidak ada pilihan, tidak ada head dengan recall agent minimum ≥ 0.85. Perlu keputusan user.

Skala lain di validasi (ρ* = 0,90): `val_selection.csv`.

## Jawaban

**(i) Terdekat ke O-cost-only (P2, ρ* = 0,90).** Selisih savings head − oracle skala yang sama (pp, CI), dan selisih ke O-cost-only absolut (pp, tanpa CI), lima teratas:

| Head | Skala | − oracle skala sama [CI] | − O-cost-only absolut |
|---|---|---|---|
| H3 | ternormalisasi ĉ/tok_in₁ ≥ θ | -22.9 [-25.7, -20.0] | -27.6 |
| B2 | ternormalisasi ĉ/tok_in₁ ≥ θ | -25.3 [-26.8, -23.6] | -30.0 |
| B3 | ternormalisasi ĉ/tok_in₁ ≥ θ | -25.4 [-28.3, -22.3] | -30.1 |
| H3 | absolut ĉ ≥ θ | -25.5 [-28.5, -22.3] | -25.5 |
| B3 | absolut ĉ ≥ θ | -25.7 [-28.5, -22.7] | -25.7 |

Terdekat: H3 dengan skala ternormalisasi ĉ/tok_in₁ ≥ θ, -22.9 [-25.7, -20.0] pp dari oracle skala yang sama.

**(ii) Mengalahkan budget token di P2 dengan recall agent minimum ≥ 0.85.** Budget token: ρ*=0.90 21.6% (recall agent min 0.591), ρ*=0.95 15.0% (recall agent min 0.729).

- ρ* = 0.90: tidak ada aturan berbasis head yang memenuhi kedua syarat.
- ρ* = 0.95: tidak ada aturan berbasis head yang memenuhi kedua syarat.

**(iii) Apakah `task_` membantu cost head.**

| Pasangan | Skema | MAE tanpa → dengan task_ (tok) | MAE validasi P2 tanpa → dengan | Δ Savings@0,90 cost-only absolut (dengan − tanpa) [CI] | Δ relatif | Δ ternormalisasi |
|---|---|---|---|---|---|---|
| H2_task vs H2 | P1 | 782,606 → 742,502 | – | 16.4 [12.5, 20.1] | 13.1 [10.1, 16.2] | 12.6 [9.5, 15.6] |
| H2_task vs H2 | P2 | 820,300 → 836,924 | 786,469 → 806,623 | -7.9 [-9.9, -6.0] | -1.2 [-2.8, 0.4] | -5.8 [-7.4, -4.2] |
| H3_task vs H3 | P1 | 782,886 → 731,251 | – | 15.2 [11.6, 18.5] | 17.6 [14.3, 20.7] | 14.4 [10.9, 17.4] |
| H3_task vs H3 | P2 | 820,921 → 815,646 | 800,907 → 798,439 | -2.3 [-3.9, -0.6] | -1.0 [-3.0, 1.0] | -4.0 [-5.7, -2.4] |

Di P1 task uji terlihat di train (agent lain), di P2 tidak. Bandingkan arah perubahan MAE dan savings di kedua skema dan di validasi P2.


## Catatan analisis (ditulis manual 2026-11-24; dikoreksi 2026-11-24)

- **(i)** Terhadap oracle skala yang sama, H3 ternormalisasi paling dekat (−22,9 pp). Terhadap O-cost-only absolut, H3 absolut paling dekat (24,1% vs 49,5%, −25,5 pp). Aturan cost-only dari semua head ≥ 22 pp di bawah oracle skala sama. (d) dengan H3 mencapai 28,0%, tetapi bukan aturan cost-only. B3 masuk lima besar walaupun MAE-nya meledak, jadi kedekatan savings tidak berarti ĉ akurat.
- **(ii)** Tidak ada. H3 absolut (24,1% @0,90) di atas budget token (21,6%), tetapi recall agent minimumnya 0,683. Pada ρ* = 0,90, hanya B2 relatif (tidak pernah berhenti, savings 0) yang memenuhi ≥ 0,85; di luar itu yang terdekat H2_task absolut (0,846; savings 13,0%). Pada ρ* = 0,95 ada yang memenuhi ≥ 0,85, tetapi savings-nya di bawah budget token (15,0%).
- **(iii)** Di P1 `task_` menaikkan savings cost-only 12,6 sampai 17,6 pp (absolut 15,2–16,4) dan menurunkan MAE. Di P2 savings turun 1,0 sampai 7,9 pp di semua skala; CI memuat nol untuk skala relatif. MAE P2: H2 +2,0%, H3 −0,6%. Ini konsisten dengan model mengenali task yang sudah terlihat, tetapi mekanisme itu tidak diuji langsung. Di validasi P2, H3_task +1,1 pp dan H2_task −2,9 pp.
- **Sanity:** B2 absolut identik dengan budget token; B2 relatif konstan, savings 0.
- **Validasi EK13:** recall agent minimum tertinggi @0,90: cost-only absolut 0,679 (B2; head ML 0,600, H3), ternormalisasi 0,721 (B1), relatif 0,645 (B3) di luar B2 relatif yang tidak pernah berhenti. @0,95 maksimum 0,828 (B1 ternormalisasi) di luar B2 relatif. Agent terendah tidak selalu deepseek (B3: gemini-3-flash-high).
- **Keputusan user 2026-11-24:** H3 untuk X1. Pilihan ini bukan hasil mekanis EK13, dan opsi yang dibaca user memuat angka test P2, jadi angka test H3 bisa optimistis.
