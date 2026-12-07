# X4: run apa yang dihentikan — `2026-12-01_x4`

Ditulis manual 2026-12-01 dari `tables.md`, `stats_tests.csv`, `cross_cells.csv`, `contrib_*.csv`, `succ_stopped_agent.csv`, dan `examples.md`. Desain EK19 (DIKONFIRMASI): tanpa anotasi manual. Folder `annotation/` dan run `2026-12-01_x4a` tidak dipakai. Folder `2026-12-01_x4_smoke` bukan hasil.

**Setting.** Prediksi uji X1 (`x1_main/2026-11-24_x1`), tanpa melatih ulang. Stop step per run diambil dari `outcomes.parquet` X1, dengan ambang hasil kalibrasi (cara (i), deployable). Run uji `usable_for_success_head`. Aturan: (b), (d), cost-only H3, budget token. Utama: unseen task (P2) ρ* = 0,90; lampiran: P2 0,95, P1 0,90 dan 0,95. Total waktu 87 s.

**Pengecekan.** `p_stack` yang dibangun ulang dari model tersimpan pada step berhenti sama persis dengan prediksi X1 (selisih maksimum 0,0, 60 fold P2). Recall (d) P2 @0,90 dari kelompok run: 1 − 511/4.256 = 0,880 (X1: 0,881).

## Jawaban RQ4

**Aturan (d) menghentikan run lebih awal, sebelum agent sempat mengedit, dan memilih run berdasarkan ĉ yang besar, bukan p' yang rendah. Run yang dihentikan (d) tetapi tidak oleh (b) tidak lebih "menyimpang" menurut besaran log dibanding run yang hanya dihentikan (b). Besaran yang sama juga tidak membedakan run gagal dari run sukses yang ikut dihentikan (d).**

### 1. Posisi berhenti (Tabel 4a, P2 @0,90)

| Aturan | Gagal dihentikan | k / T | Token dipotong / run | Belum ada edit saat berhenti |
|---|---|---|---|---|
| (b) | 363 | 0,65 [0,44, 0,82] | 0,56 [0,34, 0,78] | 19% |
| (d) | 417 | 0,34 [0,21, 0,48] | 0,87 [0,75, 0,94] | 55% |
| cost-only H3 | 331 | 0,28 [0,16, 0,44] | 0,90 [0,78, 0,96] | – |
| budget token | 498 | 0,79 [0,68, 0,90] | 0,37 [0,19, 0,53] | – |

Median [IQR]. Kolom "belum ada edit" = fraksi run yang berhenti dengan `n_edits (prefix)` = 0.

- (d) dan cost-only H3 berhenti di sepertiga awal run; (b) dan budget token berhenti di paruh akhir.
- Run gagal yang dihentikan oleh keempat aturan lebih panjang dan lebih mahal daripada run gagal yang tidak dihentikan (T 80–96 vs 42–50 step; 2,5–3,2 vs 0,8–1,0 Mtok). Ini konsisten dengan aturan yang memilih run mahal, tetapi tidak menunjukkan bahwa yang dipilih adalah run yang menyimpang.
- **Run sukses yang ikut dihentikan mirip dengan run gagal yang dihentikan, untuk semua aturan.** Untuk (d): k/T 0,34 vs 0,34, edit sebelum berhenti 0 vs 0, run tanpa edit saat berhenti 52% vs 55%, T 74 vs 80 step. Besaran log ini tidak membedakan keduanya.

### 2. Sel silang (d) vs (b) pada run gagal (Tabel 4b)

| Setting | Keduanya | Hanya (d) | Hanya (b) | Tidak keduanya | Token dipotong (d) / (b), % token gagal |
|---|---|---|---|---|---|
| P2 0,90 | 198 | 219 | 165 | 1.124 | 35,3 / 25,9 |
| P2 0,95 | 103 | 162 | 107 | 1.334 | 24,1 / 15,8 |
| P1 0,90 | 128 | 139 | 179 | 1.017 | 28,1 / 23,8 |
| P1 0,95 | 43 | 107 | 131 | 1.182 | 16,8 / 13,0 |

Di P2 @0,90, "hanya (d)" memotong 13,4% token gagal dan "hanya (b)" 8,8%. "Keduanya" memotong 21,9% via (d) dan 17,1% via (b).

**Uji hanya (d) vs hanya (b), P2 @0,90** (Mann–Whitney, Holm atas 30 besaran, r = rank-biserial, positif = "hanya (d)" lebih besar; `stats_tests.csv` memuat semuanya). Median (d) / (b):

| Besaran | Median | r | Holm < 0,05 |
|---|---|---|---|
| T (step) | 67 / 81 | −0,28 | ya |
| total token (M) | 1,71 / 2,65 | −0,36 | ya |
| jumlah edit (run lengkap) | 8 / 16 | −0,36 | ya |
| fraksi perintah berulang (run lengkap) | 0,054 / 0,078 | −0,23 | ya |
| error streak terpanjang (run lengkap) | 2 / 2 | −0,02 | tidak |
| LimitsExceeded | 0,04 / 0,08 (proporsi) | −0,05 | tidak |
| flag loop / error streak / no-progress (run lengkap) | 0,37 / 0,41; 0,21 / 0,19; 0,95 / 0,90 (proporsi) | −0,04; +0,02; +0,06 | tidak |
| k / T | 0,38 / 0,75 | −0,72 | ya |
| fraksi token dipotong | 0,84 / 0,44 | +0,72 | ya |
| jumlah edit sampai berhenti | 0 / 10 | −0,76 | ya |
| pernah test sampai berhenti | 0,05 / 0,56 (proporsi) | −0,51 | ya |
| fraksi perintah berulang sampai berhenti | 0 / 0,056 | −0,50 | ya |
| step sejak edit terakhir saat berhenti | 13 / 3 | +0,50 | ya |

Pada run lengkap, run "hanya (d)" lebih pendek, lebih murah, dan sedikit kurang berulang daripada "hanya (b)". Flag heuristik, error streak, dan LimitsExceeded tidak berbeda bermakna. Pada titik berhenti, perbedaan terbesar adalah waktu: (d) berhenti di fase eksplorasi (belum mengedit, belum menjalankan test), sedangkan (b) berhenti setelah agent mengedit dan menguji. Besaran prefix tidak sebanding langsung antar sel karena diukur pada titik berhenti yang berbeda.

Arah yang sama muncul di keempat setting untuk k/T, fraksi token dipotong, edit sampai berhenti, test sampai berhenti, perintah berulang sampai berhenti, dan T. Jumlah besaran dengan Holm < 0,05: 15 (P2 0,90), 16 (P2 0,95), 17 (P1 0,90), 16 (P1 0,95), dari 30.

### 3. Alasan keputusan (`pred_contrib`, P2 @0,90, step berhenti)

| Sel | n | median p' | median ĉ (Mtok) | pangsa \|kontribusi\| p': `cost_` / `beh_` / `stack_c_hat` |
|---|---|---|---|---|
| keduanya | 198 | 0,559 | 2,24 | 0,25 / 0,64 / 0,11 |
| hanya (d) | 219 | 0,621 | 2,61 | 0,22 / 0,61 / 0,16 |
| hanya (b) | 165 | 0,450 | 0,74 | 0,37 / 0,60 / 0,02 |

- Stop "hanya (d)" terjadi pada p' yang lebih tinggi daripada "hanya (b)" (0,621 vs 0,450), tetapi dengan ĉ 3,5× lebih besar (2,61 vs 0,74 Mtok). **Stop "hanya (d)" didominasi ĉ, bukan oleh p' yang rendah.**
- Di model p' sendiri, fitur teratas "hanya (d)" adalah `stack_c_hat` (rata-rata |kontribusi| 0,227, arah negatif). Di "hanya (b)" fitur teratas `cost_log_tokens_in` (0,411, negatif), sedangkan `stack_c_hat` kecil (0,041).
- ĉ H3 sendiri lebih banyak digerakkan fitur `beh_` daripada `cost_` (pangsa `beh_` 0,76–0,84). Fitur teratas ĉ di "hanya (d)": `beh_n_actions_sum`, `beh_thought_len_mean`, `cost_log_c_tok`, `beh_k`, `beh_n_edit`. Jadi "didominasi biaya" berarti didominasi prediksi sisa biaya, yang dibangun dari fitur perilaku dan biaya.
- `pred_contrib` hanya dihitung untuk P2 @0,90.

### 4. Run sukses yang ikut dihentikan (deepseek-3-2-high)

- (d) menghentikan 511 run sukses di P2 @0,90 (b: 388). Agent terbanyak: deepseek 126 dari 350 (36%; b 89), gemini-3-flash 70 (b 37), haiku 57, gemini-3-pro 54. "Hanya (d)" pada run sukses: deepseek 71, gemini-3-flash 51.
- Run sukses deepseek panjang dan mahal: median T 78 step dan 1,65 Mtok, vs 40 step dan 0,61 Mtok untuk run sukses agent lain. Run sukses deepseek yang dihentikan (d) berhenti di median k/T 0,28 tanpa edit, dengan median 2,15 Mtok dipotong.
- Ini konsisten dengan penjelasan X1/X3: (d) memakai ĉ, sehingga agent yang run suksesnya pun mahal kehilangan recall. Penjelasan ini berbasis median dan tidak diuji sebagai efek kausal.

### 5. Contoh (`examples.md`, dipilih acak dengan seed EK3)

- **Hanya (d):** `gpt-5-mini::django__django-13158`, T 29 step. Berhenti di step 19 (0,66 T) setelah 19 step membaca/mencari tanpa edit; p' turun pelan 0,77 → 0,64, ĉ naik 0,39 → 2,96 Mtok. 0,25 Mtok dipotong (58%).
- **Hanya (b):** `glm-5-high::django__django-16256`, T 110 step, 4,03 Mtok. Berhenti di step 87 (0,79 T) setelah test berulang; p' 0,42. Ketiga flag heuristik menyala di run lengkap. 1,55 Mtok dipotong (39%).

## Keterbatasan

- Besaran log (`obs_status`, `test_result`, kategori aksi) adalah heuristik regex dari D0, tanpa label berlabel. Flag loop / error streak / no-progress tanpa klaim precision (EK19). No-progress (run lengkap) menyala di 95–98% run yang dihentikan di P2 @0,90, sehingga hampir tidak membedakan.
- Besaran deskriptif dan uji asosiasi, bukan analisis kausal. Uji memperlakukan run sebagai independen; run berbagi task dan agent. Besaran biner diuji dengan Mann–Whitney.
- Hanya satu operating point per aturan (ambang dari kalibrasi X1), seed tunggal. H3 dipilih setelah angka test P2 X2 dilihat (EK13).
- EK3 (seed) dan keputusan lain berstatus USULAN tetap berlaku seperti di X1.
