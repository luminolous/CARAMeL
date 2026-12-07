# CARAMeL: ringkasan hasil X1–X4

Ditulis 2026-12-01 (task 08). Semua angka di dokumen ini diambil dari file CSV yang disebut di bagian "Sumber angka". Tabel dan figure paper dibuat ulang oleh `notebooks/paper_figures.ipynb` ke `results/paper/`. Semua keputusan EK1–EK21 berstatus `DIKONFIRMASI`.

**Setting.** 12 agent pool utama, SWE-bench Verified. Savings = % token (u = `tokens_in` + `tokens_out`) yang dihemat dibanding menjalankan semua run sampai selesai. Recall = fraksi run sukses yang tidak dihentikan. Dua skema split, keduanya tanpa agent uji di train: P1 (leave-one-agent-out, 12 fold, task uji ikut di train untuk agent lain; 5.088 run uji dievaluasi, 4 dikeluarkan) dan **P2 (agent dan task uji tidak terlihat, 60 fold; 5.983 run uji dievaluasi, 6 dikeluarkan; skema utama)**. Run dikeluarkan karena tidak `usable_for_success_head`.

**Tiga cara evaluasi.** (i) Savings@ρ*: ambang dikalibrasi di role `calib` (run agent lain), lalu diterapkan ke test; ini performa yang bisa dipakai (deployable), tetapi recall yang tercapai berbeda antar aturan. (ii) matched-recall: satu ambang per skema dipilih di test sehingga recall pooled tepat ≥ ρ*; semua aturan dibandingkan pada recall yang sama. (iii) AUSC: luas di bawah kurva Savings–recall pada recall 0,80–1,00. (ii) dan (iii) adalah diagnostik nilai aturan, karena ambang dipilih di test. CI: bootstrap berpasangan per `instance_id`, 1000×, seed 20261102.

## Ringkasan satu halaman

**RQ1. Apakah aturan sadar biaya (d) p'/ĉ < τ menghemat lebih banyak daripada aturan peluang (b) 1 − p' pada recall yang sama?** Ya, sekitar 3–5 pp token. Klaim utama memakai (ii) dan (iii) (EK20):

- P2 (ii): d − b = **4,6 [2,5, 6,7]** pp @0,90 dan **3,1 [1,1, 5,0]** pp @0,95. (iii) AUSC: **4,1 [2,5, 5,8]** pp.
- P1 (ii): d − b = 3,5 [1,4, 6,3] @0,90 dan 4,1 [1,6, 6,5] @0,95. (iii): 4,1 [2,2, 6,2].
- Pada (ii) @0,90 P2: (b) 19,0 [17,1, 21,3]%, (d) 23,6 [21,7, 26,1]%.
- Gain berasal dari ĉ di dalam aturan. (d) − cost-only H3 (ĉ ≥ θ) hanya 1,5 [0,4, 2,3] pp di P2 (ii) @0,90 dan 1,4 [0,8, 2,0] di (iii); (c) − (a) 5,1 [3,2, 7,5]; stacking ĉ ke p (b − a) 0,7 [−0,3, 1,8]. Tanpa fitur `cost_` (A1) d − b tetap 5,5 [3,4, 7,6]; dengan fitur `cost_` saja (A2) 0,9 [−0,9, 2,0].
- **(i) deployable, berdampingan:** P2 @0,90 (b) 18,3 [16,1, 20,6]% dengan recall pooled 0,909, (d) 27,9 [25,3, 30,6]% dengan recall pooled 0,881; d − b (i) 9,6 [7,4, 11,7]. @0,95: 7,2 [5,3, 9,1]. P1 @0,90: 5,4 [3,0, 7,8]. Selisih (i) lebih besar daripada (ii) karena (i) mencampur nilai aturan dengan selisih recall: ambang yang dikalibrasi pada agent lain memberi (d) recall lebih rendah daripada (b) (P2 @0,90: 0,881 vs 0,909, target 0,90). Selisih (i) tidak dibaca sebagai gain murni aturan.
- **Recall per agent (i):** recall agent minimum (d) P2 @0,90 = 0,640 (deepseek-3-2-high), (b) 0,746 (deepseek). Lihat "Keterbatasan hasil".

**RQ2. Seberapa jauh dari oracle?** Jauh. O-cost (p/C dengan C sebenarnya) − (d) di P2 (ii): **20,5 [18,2, 23,3]** pp @0,90, 17,0 [14,4, 19,8] @0,95, AUSC 18,6 [16,5, 20,7]. (d) menutup 15–18% jarak O-cost − (b) (P2 (ii) @0,90: 4,6 dari 25,2 pp; @0,95: 3,1 dari 20,0; AUSC: 4,1 dari 22,6). O-cost − O-cost-only ≈ 0 di P2 (−0,8 [−1,4, −0,1] (ii) @0,90): dengan biaya sebenarnya, p tidak menambah nilai, jadi jarak ke oracle hampir seluruhnya jarak kualitas ĉ. O-outcome (hentikan semua run gagal di step k_min) menghemat 40,4 [36,1, 44,7]% dengan recall 1,0. Di X2, head ĉ yang lebih baik dari sisi MAE tidak selalu menghasilkan savings yang lebih besar (Figure 2); H1–H4 berbeda < 0,03 Mtok MAE.

**RQ4. Run apa yang dihentikan?** (P2 @0,90, cara (i), X4.) Aturan (d) berhenti lebih awal dan memilih run berdasarkan ĉ yang besar, bukan run yang lebih menyimpang. Median posisi berhenti pada run gagal k/T: (d) 0,34, (b) 0,65; 55% run gagal yang dihentikan (d) belum mengedit apa pun saat berhenti, vs 19% untuk (b). Run gagal yang hanya dihentikan (d) (219) dibanding yang hanya dihentikan (b) (165): p' saat berhenti lebih tinggi (median 0,621 vs 0,450) dengan ĉ 3,5× lebih besar (2,61 vs 0,74 Mtok); run lengkapnya lebih pendek (T 67 vs 81 step) dan lebih murah (1,71 vs 2,65 Mtok); flag loop, error streak, no-progress, error streak terpanjang, dan LimitsExceeded tidak berbeda bermakna (Holm ≥ 0,05). Run sukses yang ikut dihentikan (d) tidak bisa dibedakan dari run gagal yang dihentikan dengan besaran log (k/T 0,34 vs 0,34; tanpa edit saat berhenti 52% vs 55%; T 74 vs 80 step). (d) menghentikan 126 dari 350 run sukses deepseek-3-2-high; run sukses deepseek panjang dan mahal (median 78 step, 1,65 Mtok, vs 40 step, 0,61 Mtok untuk agent lain).

## Tabel utama

### Tabel 1. Aturan stop, P2, ρ* = 0,90 (`results/paper/table1_rules.csv`)

| Aturan | (i) Savings [CI] | (i) recall | (i) recall agent min | (ii) Savings [CI] | (ii) recall agent min | (iii) AUSC [CI] |
|---|---|---|---|---|---|---|
| (a) 1 − p | 18,8 [16,6, 21,2] | 0,905 | 0,757 (deepseek) | 18,3 [16,1, 20,6] | 0,800 (deepseek) | 17,8 [16,2, 19,7] |
| (b) 1 − p' | 18,3 [16,1, 20,6] | 0,909 | 0,746 (deepseek) | 19,0 [17,1, 21,3] | 0,777 (deepseek) | 18,8 [17,1, 20,6] |
| (c) p / ĉ | 27,8 [25,2, 30,4] | 0,881 | 0,631 (deepseek) | 23,5 [21,5, 25,9] | 0,749 (deepseek) | 22,7 [21,0, 25,0] |
| **(d) p' / ĉ (CARAMeL)** | 27,9 [25,3, 30,6] | 0,881 | 0,640 (deepseek) | **23,6 [21,7, 26,1]** | 0,763 (deepseek) | **22,8 [21,1, 25,1]** |
| cost-only ĉ | 24,1 [21,7, 26,7] | 0,896 | 0,683 (deepseek) | 22,1 [20,3, 24,8] | 0,786 (gemini-3-flash) | 21,5 [19,8, 23,5] |
| budget token | 21,6 [19,5, 23,8] | 0,879 | 0,591 (deepseek) | 18,6 [16,4, 20,7] | 0,680 (deepseek) | 17,9 [16,2, 19,7] |
| budget step | 20,3 [18,4, 22,4] | 0,882 | 0,463 (deepseek) | 17,8 [15,8, 19,9] | 0,603 (deepseek) | 17,4 [15,7, 19,2] |
| rule-based flags | 86,4 [85,4, 87,4] | 0,207 | 0,040 (deepseek) | – | – | – |
| O-cost (p / C) | 49,5 [46,3, 52,6] | 0,875 | 0,574 (deepseek) | 44,2 [41,5, 47,2] | 0,680 (deepseek) | 41,4 [38,9, 44,0] |
| O-cost-only (C) | 49,5 [46,3, 52,7] | 0,879 | 0,591 (deepseek) | 45,0 [42,3, 48,0] | 0,683 (deepseek) | 42,0 [39,7, 44,6] |
| O-outcome | 40,4 [36,1, 44,7] | 1,000 | 1,000 | – | – | – |

P2 @0,95, P1, dan semua ρ* ada di `table1_rules.md`. Rule-based tidak punya ambang dan recall-nya 0,207, jadi savings-nya tidak sebanding.

### Tabel 1b. Selisih berpasangan (`results/paper/table1b_gains.csv`)

| Skema | Pasangan | (i) 0,90 | (ii) 0,90 | (i) 0,95 | (ii) 0,95 | (iii) AUSC |
|---|---|---|---|---|---|---|
| P2 | d − b | 9,6 [7,4, 11,7] | 4,6 [2,5, 6,7] | 7,2 [5,3, 9,1] | 3,1 [1,1, 5,0] | 4,1 [2,5, 5,8] |
| P2 | d − cost-only | 3,8 [2,8, 4,9] | 1,5 [0,4, 2,3] | 4,1 [2,9, 5,4] | 1,6 [0,4, 2,7] | 1,4 [0,8, 2,0] |
| P2 | d − budget token | 6,3 [4,0, 8,6] | 5,1 [2,9, 7,2] | 2,6 [0,6, 4,7] | 2,4 [0,4, 4,3] | 4,9 [3,1, 6,7] |
| P2 | O-cost − d | 21,6 [18,7, 24,5] | 20,5 [18,2, 23,3] | 20,6 [17,6, 23,5] | 17,0 [14,4, 19,8] | 18,6 [16,5, 20,7] |
| P1 | d − b | 5,4 [3,0, 7,8] | 3,5 [1,4, 6,3] | 3,6 [1,4, 5,6] | 4,1 [1,6, 6,5] | 4,1 [2,2, 6,2] |
| P1 | d − cost-only | 1,9 [1,1, 2,6] | 0,3 [−0,2, 1,4] | 0,9 [0,0, 1,8] | 1,1 [0,3, 2,1] | 0,9 [0,6, 1,3] |
| P1 | O-cost − d | 15,4 [12,3, 18,3] | 20,9 [18,1, 23,3] | 12,0 [9,1, 14,6] | 17,6 [14,9, 20,2] | 18,5 [16,4, 20,5] |

### Tabel 3b. Kalibrasi ulang dengan run berlabel agent uji (R6, cara (i), `results/paper/table3b_recalibration.csv`)

Savings / recall pooled / recall agent minimum (agent), ρ* = 0,90. Tanpa melatih ulang; τ/θ dikalibrasi hanya pada n run `recal_pool` agent uji (task disjoint dari test).

| Skema | Kalibrasi | (b) | (d) | cost-only | d − b (i) |
|---|---|---|---|---|---|
| P2 | agent lain (X1) | 18,3 / 0,909 / 0,746 (deepseek) | 27,9 / 0,881 / 0,640 (deepseek) | 24,1 / 0,896 / 0,683 (deepseek) | 9,6 [7,4, 11,7] |
| P2 | 10 run agent uji | 19,0 / 0,871 / 0,783 (gpt-5-mini) | 28,2 / 0,842 / 0,712 (glm-5) | 28,2 / 0,834 / 0,692 (glm-5) | 9,1 [6,9, 11,1] |
| P2 | 25 run agent uji | 16,7 / 0,899 / 0,868 (sonnet-4-5) | 24,4 / 0,886 / 0,808 (glm-5) | 23,2 / 0,884 / 0,791 (glm-5) | 7,6 [5,6, 9,7] |
| P1 | agent lain (X1) | 15,7 / 0,925 / 0,698 (deepseek) | 21,2 / 0,921 / 0,763 (deepseek) | 19,3 / 0,925 / 0,783 (gemini-3-flash) | 5,4 [3,0, 7,8] |
| P1 | 10 run agent uji | 8,9 / 0,949 / 0,859 (gpt-5-mini) | 17,6 / 0,910 / 0,513 (kimi-k2-5) | 16,0 / 0,915 / 0,526 (kimi-k2-5) | 8,6 [6,5, 10,7] |
| P1 | 25 run agent uji | 11,4 / 0,942 / 0,892 (gemini-3-flash) | 14,7 / 0,940 / 0,808 (glm-5) | 15,6 / 0,933 / 0,837 (glm-5) | 3,2 [1,1, 5,4] |

Dengan 25 run, recall agent minimum (d) P2 naik dari 0,640 ke 0,808, dan d − b (i) turun ke 7,6. Pada ρ* = 0,95 dengan 25 run, d − b (i) P2 = 1,5 [−0,2, 3,2] dan P1 = −0,1 [−1,8, 1,6]; recall pooled (d) dan (b) di situ setara (P2 0,951 vs 0,951). Dengan 10 run (median 6 run sukses), ρ* 0,90 dan 0,95 memberi ambang yang sama, dan recall pooled turun di bawah X1. Satu sampel per fold.

### Tabel lain

- Tabel 2 (head biaya X2): `results/paper/table2_cost_heads.md`. Figure 2: `results/paper/figure2_mae_vs_savings_P2.png`.
- Tabel 3 (validitas X3: ablasi, shortcut, satuan biaya, k_min, kalibrasi, leakage): `results/paper/table3_validity.md`.
- Tabel 4a–4c (X4): `results/paper/table4a_stopped_groups.md`, `table4b_cross_cells.md`, `table4c_tests_only_d_vs_only_b.md`.
- Figure 1 (kurva Savings–recall): `results/paper/figure1_P2.png`, `figure1_P1.png`.

## Sumber angka

| Angka | Run | File |
|---|---|---|
| RQ1, RQ2, Tabel 1, 1b, Figure 1 | `x1_main/2026-11-24_x1` | `metrics.csv` ((i)), `diag_rules.csv`, `diag_gains.csv` ((ii), (iii)), `per_agent.csv`, `curves.parquet` |
| Jumlah run uji dan dikeluarkan | `x1_main/2026-11-24_x1` | `summary.md` |
| Tabel 2, Figure 2, perbandingan head | `x2_cost_head/2026-11-24_x2_nob3` | `metrics.csv`, `quality.csv` |
| Tabel 3, A1/A2, USD, P1 − P2 | `x3_validity/2026-11-24_x3` | `*/eval_*.csv`, `diag_*.csv`, `tables.md` |
| Tabel 3b (R6) | `x3_validity/2026-12-01_x3_r6` | `R6_{0,10,25}/eval_metrics.csv`, `eval_gains.csv`, `manifest.json` |
| RQ4, Tabel 4a–4c | `x4_deviation/2026-12-01_x4` | `tables.md`, `run_measures.parquet`, `cross_cells.csv`, `stats_tests.csv`, `contrib_*.csv`, `succ_stopped_agent.csv` |
| Tabel paper | – | `results/paper/*.csv` (dibangun dari file di atas oleh `notebooks/paper_figures.ipynb`) |

Run yang **bukan hasil**: `x3_validity/2026-11-24_x3_smokeR`, `2026-11-24_x3_smokeA`, `x4_deviation/2026-12-01_x4_smoke`; arsip tidak dipakai: `x4_deviation/2026-12-01_x4a` (anotasi, diganti EK19), `x2_cost_head/2026-11-24_x2` dan `2026-11-24_x2_b3clip` (memuat B3, diganti `x2_nob3`).

## Keterbatasan

**Data (dari D0, `docs/data_report_d0.md` §12).** Satu benchmark (SWE-bench Verified, 500 task) dan satu scaffold (mini-SWE-agent v2.0.0, Bash Only), 12 agent dengan base LLM berbeda; hasil belum tentu transfer ke scaffold atau benchmark lain. Label 2 run sonnet tidak diketahui (dikeluarkan dari Success Head). Reasoning tersembunyi tidak disimpan, sehingga `thought_len = 0` di sebagian besar step untuk banyak agent. Status observasi (`obs_status`, `test_result`, kategori aksi) adalah heuristik regex. Harga USD per tanggal pengambilan, bukan per tanggal run. Izin pakai pool utama tidak dinyatakan (K20).

**Metode.**
- Kalibrasi lintas agent tanpa jaminan: τ dikalibrasi pada run agent lain, sehingga recall pada agent uji tidak dijamin mencapai ρ*. Ambang (ii) dan (iii) dipilih di test; keduanya mengukur nilai aturan, bukan performa deployable.
- k_min = 3 (sensitivitas k_min = 5 di X3: d − b (ii) P2 4,5, tidak berubah).
- Satu backbone (LightGBM, hyperparameter tetap) dan seed tunggal. CI hanya memuat variasi sampling task, bukan variasi pelatihan atau seed.
- Head biaya H3 dipilih user setelah melihat angka test P2 X2 (EK13), jadi angka H3 bisa sedikit optimistis. H1–H4 setara di validasi internal.
- Konversi USD di X3 memakai harga tercampur run sampai step k (EK21). τ dalam USD tidak transfer antar agent dengan harga berbeda: recall (d) R3 0,793 (min 0,174) dan R4 0,828 (min 0,432) di P2; recall per agent berkorelasi negatif dengan harga (Spearman −0,83 sampai −0,96). Gain d − b (i) dalam USD (22,0 dan 27,6) bukan gain.
- X4 memakai besaran log dan uji asosiasi (Mann–Whitney, Holm), memperlakukan run sebagai independen walaupun run berbagi task dan agent. Tidak ada anotasi manual (EK19); tidak ada klaim precision untuk flag heuristik.
- R6 memakai satu sampel run per fold; variasi antar sampel tidak diukur.

**Hasil: agent dengan recall uji di bawah target > 3 pp (cara (i)).**
- P2 @0,90: (d) deepseek-3-2-high 0,640, claude-4-5-haiku-high 0,830, gemini-3-flash-high 0,815, gemini-3-pro-high 0,847, glm-5-high 0,865; (b) deepseek 0,746, haiku 0,845.
- P2 @0,95: (d) deepseek 0,791, haiku 0,893, gemini-3-flash 0,902; (b) deepseek 0,889, haiku 0,916.
- P1 @0,90: (d) deepseek 0,763, gemini-3-flash 0,802; (b) deepseek 0,698. P1 @0,95: (d) deepseek 0,881, gemini-3-flash 0,873; (b) deepseek 0,807.
- Recall pooled (d) P2 @0,90 = 0,881, di bawah target 0,90. Dengan kalibrasi 25 run agent uji (R6), recall agent minimum (d) P2 naik ke 0,808, tetapi recall pooled tetap 0,886.
- Sumber: `x1_main/2026-11-24_x1/per_agent.csv` (CI Clopper–Pearson di kolom `recall_ci_low`/`recall_ci_high`).

## Pilihan desain (EK, semua dikonfirmasi)

| EK | Pilihan | Alasan singkat |
|---|---|---|
| EK3 | Seed tunggal 20261102 untuk semua proses acak | Reproduksibilitas; sama dengan D0 (K19). Variasi seed tidak diukur. |
| EK4 | Semua step sebelum submit; bobot 1/T_run; evaluasi hanya run `usable_for_success_head` | Setiap run berbobot sama di training; run panjang tidak mendominasi. |
| EK5 | Keputusan setelah output step k, k ≥ k_min = 3; run yang dihentikan membayar c_k | Monitor hanya membaca step yang sudah terjadi; awal run terlalu sedikit sinyal. |
| EK6 | Fitur biaya log1p dan rasio di dalam run; tanpa statistik agent uji | Menghindari normalisasi transduktif dari agent uji. |
| EK7 | Fitur utama `beh_` + `cost_`; `txt_` dan `task_` hanya ablasi | X0: teks tidak menambah, `task_` merugikan di task baru (A4 di X3). |
| EK8 | Satuan biaya utama token; USD hanya di X3 | Token tersedia untuk semua agent dan tidak bergantung harga. |
| EK9 | Kalibrasi kuantil berbobot per agent di `calib` | Agent dengan resolve rate tinggi tidak mendominasi ambang. |
| EK10 | Hyperparameter LightGBM tetap, early stopping pada validasi internal | Tidak ada tuning pada test; perbandingan aturan tidak bergantung tuning. |
| EK11 | p' di-stack pada ĉ dengan cross-fitting 5-fold per task | ĉ di train tidak bocor ke p'. |
| EK13 | Head biaya H3 (`beh_` + `cost_`, target relatif) | Dipilih user; H1–H4 setara di validasi. |
| EK14 | Recall Clopper–Pearson; selisih savings bootstrap berpasangan per `instance_id` | Run berbagi task; resampling task menjaga korelasi. |
| EK16 | Savings pooled (utama) dan makro per agent; recall pooled dan per agent | Pooled = penghematan total; per agent memperlihatkan agent yang dirugikan. |
| EK17 | Recall agent minimum dilaporkan, bukan syarat | Tidak ada head yang memenuhi ≥ 0,85, termasuk oracle. |
| EK19 | X4 tanpa anotasi manual | Besaran log objektif cukup untuk RQ4; anotasi tidak dikerjakan. |
| EK20 | Klaim RQ1 dari (ii)/(iii); (i) berdampingan | (i) mencampur nilai aturan dengan selisih recall. |
| EK21 | Konversi USD dengan harga tercampur run; keterbatasan | Dicatat, tidak diubah. |

Keputusan lain (EK1, EK2, EK12, EK13b, EK15, EK18) dan riwayatnya ada di `.agents/context/decisions.md`. Tidak ada EK yang masih `USULAN`.
