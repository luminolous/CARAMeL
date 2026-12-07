# Log eksperimen CARAMeL

Satu entri per task: tanggal, task, run_name, angka kunci, keputusan terbuka, hal yang tidak terverifikasi.

---

## 2026-11-15 · Task 00: setup repo dan data

- **Environment:** `.venv` Python 3.12.4 (Windows 11, 16 logical core, RAM ±19,7 GB). Install via `uv 0.13.1`, 116 paket + `caramel` editable, ±61 detik. Versi utama: numpy 2.5.4, pandas 3.1.1, pyarrow 26.0.1, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, pyyaml 6.0.3, pytest 9.2.0. Versi persis di `requirements.lock.txt`. `import lightgbm` jalan.
- **Manifest:** `scripts/make_manifest.py` menulis `data/MANIFEST.sha256` (19 file: 5 file utama, 13 `step_text/` termasuk agent aux `gemini-3-5-flash`, 1 file reference). Kelima file utama cocok dengan prefix SHA-256 tanggal 14 November 2026.
- **Package:** `src/caramel/{__init__,paths,manifest,data,io}.py`. Loader memverifikasi checksum file sekali per proses (`verify=False` untuk tes cepat), filter `pool == "main"` secara default. `deviation.py` sudah membaca `configs/deviation_rules.yaml` dari root (`parents[2]`), dicek lewat tes.
- **Tes:** `tests/test_data.py`, 11 tes lolos (4,9 detik): checksum, 6.000 run main / 12 agent / 500 task, 5.983 usable Success Head, 6.000 usable cost head, jumlah role per skema, 12 fold P1 + 60 fold P2, setiap fold mencakup 6.000 run tepat sekali, `test_agent` tidak pernah di `train`/`calib`, task uji P2 disjoint dari task `train`/`calib`, 61 run kandidat leakage ada di pool main, 305.972 step main dengan 1 step `after_final_submit`.
- **Rumah tangga:** `pyproject.toml`, `.gitignore`, folder `artifacts/ results/ notebooks/ experiments/ scripts/ tests/`. `test.py` kosong dihapus. Repo belum di-`git init` (tidak diminta).
- **Catatan:** nama file prediksi memakai `fold_id` dengan `:` diganti `__` (`:` tidak valid di nama file Windows), lihat `io.write_preds`. pandas yang terpasang adalah 3.x (string dtype default `str`).
- **Tidak terverifikasi:** —

## 2026-11-15 · Task 01: fitur prefix

- **`beh_`/`cost_`** (`src/caramel/features.py`, vektor per run via groupby/cumsum/rolling; detektor deviation memakai `detect_run` per run): `artifacts/features/base.parquet` berisi 305.971 baris (= 305.972 step main − 1 step `after_final_submit`), 5.989 run (11 run main `infra_error` tanpa step tidak punya baris). 58 fitur `beh_` (4 kategorikal) + 7 fitur `cost_`. Waktu build ±2,3 detik (load 0,2 s + build 2,1 s).
- **Teks** (`src/caramel/text.py`, `TextFeaturizer.fit/transform`, EK7): 32 `txt_` + 32 `task_`. Fold `P2:gpt-5-mini:t0`: 239.112 baris (train 200.732, calib 36.451, test 1.929), fit 50.000 baris + 340 task dalam 15,2 s, transform 25,0 s, total 40,2 s, RSS akhir 0,68 GB. Di bawah batas 5 menit, jadi tidak perlu pengurangan. Explained variance SVD: txt 0,157, task 0,166.
- **Total fitur grup utama:** 129 (`results/features_summary.md`).
- **Tes:** 25 lolos (51,8 s): `test_data.py` 11, `test_feature_causality.py` 4 (20 run acak; semua k dipotong = run penuh; step > k diacak/diubah tidak mengubah fitur ≤ k; jumlah baris parquet), `test_feature_contract.py` 6 (kolom terlarang, `id_` tidak ada, mengacak `C_tok`/`C_usd`/`label` tidak mengubah fitur, kolapsing `rare` hanya dari train), `test_no_test_leakage.py` 4 (fit teks hanya memakai `run_id` role `train` dan task `train` pada P1 dan P2, agent uji tidak ada di fit, task uji P2 tidak ada di fit, transform teks kausal).
- **Sanity check** (bukan hasil): Spearman |ρ| terbesar terhadap label pada k=10, train `P1:gpt-5-mini` sekitar 0,09–0,11 (`beh_n_edit`, `beh_streak_no_write`, `beh_flag_no_progress`, `txt_svd_9`).
- **Default yang disetujui user (2026-11-15), tidak ada di spec:** event/streak/rate error = `obs_status` ∈ {error, timeout} (sama persis dengan step yang `error_type`-nya tidak null: 40.050); `test_result = error` dihitung terpisah (`beh_n_test_error`, fitur tambahan di luar spec), `beh_n_test_fail` hanya `fail`; teks task hanya `problem_statement` (EK7, bukan + `hints_text` seperti `feature_contract.md` §7); `step_text` agent aux dilewati.
- **Catatan:** `beh_last_error_type` disimpan mentah (null → `none`); penggabungan kategori < 0,5% train ke `rare` bergantung fold, jadi dilakukan per fold lewat `collapse_rare_categories` (dipakai di task 02). `beh_n_write` hampir identik dengan `beh_n_edit` (`is_write` ≈ kategori edit); dibiarkan sesuai spec. Keputusan EK3, EK4, EK6, EK7 masih `USULAN`.
- **Tidak terverifikasi:** waktu teks hanya diukur di 1 fold P2 (fold P2 lain dengan agent run panjang bisa sedikit lebih lama); tes kausalitas teks hanya 1 run.

## 2026-11-15 · Task 02: library inti

- **Kode:** `src/caramel/{heads,rules,calibration,evaluation,baselines,pipeline}.py`, `experiments/dev_trial.py`, `scripts/tune_success_head.py`, `configs/lgbm.yaml`.
  - Aturan stop memakai skor dan operator generik (`ge`/`lt`): (a), (b), (c), (d), O-cost, O-outcome, budget step/token, rule-based, plus `a:<kolom>` untuk baseline.
  - Head: SuccessHead, CostHead H1–H4 dan B1–B3, StackedSuccessHead dengan OOF 5-fold GroupKFold.
  - Model stage membuang kolom evaluasi dari baris calib/test sebelum head melihatnya.
- **Tes:** 51 lolos (79 s), di antaranya `test_calibration.py` 9, `test_rules.py` 10, `test_evaluation.py` 6, `test_pipeline.py` 2. Tes pipeline: mengacak `label`, `C_tok`, `T`, `usable`, dan `c_usd` baris calib/test memberi prediksi identik.
- **Penyesuaian EK10 (sekali, di 2 fold P1, validasi internal):** Success Head memakai `num_leaves=15`, `min_child_samples=2000`, `feature_fraction=0.5`. Dengan default, early stopping terjadi di ronde 5–14. AUROC validasi internal naik 0,61→0,65 (`P1:gpt-5-mini`) dan 0,57→0,64 (`P1:claude-4-5-sonnet-high`). Cost head tetap default. Dicatat di "Usulan revisi" `decisions.md`.
- **Uji coba** (sanity check, bukan hasil; ρ*=0,90, k_min=3; run_name `dev/2026-11-15_trial2`, `dev/2026-11-15_trial3_sonnet`; `trial` = sebelum penyesuaian):

  | Fold | AUROC p (semua step) | MAE ĉ (bias) | (a) recall / savings | (b) | (c) | (d) | O-cost | budget step |
  |---|---|---|---|---|---|---|---|---|
  | P1:gpt-5-mini | 0,818 | 615k (+604k) | 0,991 / 25,0% | 0,987 / 29,7% | 0,944 / 34,5% | 0,944 / 38,0% | 1,000 / 0,0% | 1,000 / 0,0% |
  | P2:gpt-5-mini:t0 | 0,561 | 485k (+480k) | 0,982 / 0,9% | 0,982 / 0,5% | 1,000 / 13,0% | 0,964 / 15,0% | 1,000 / 0,0% | 1,000 / 0,0% |
  | P2:claude-4-5-sonnet-high:t0 | 0,594 | 435k (−129k) | 0,986 / 2,0% | 0,971 / 1,5% | 0,971 / 5,4% | 0,971 / 3,4% | 0,929 / 20,9% | 0,971 / 3,9% |

- **Waktu dan memori per fold:** 78–99 s, RSS ≤ 1,2 GB. Rinciannya: teks 19–23 s, Success Head 2–4 s, cost head 9–13 s, stacking OOF 46–58 s. **Estimasi 72 fold:** model stage ±1,6–2,0 jam (ditambah ±1 menit per fold kalau semua baseline learned ikut). Rule stage beberapa menit (bootstrap 1000×, sweep AUSC).
- **Catatan kewajaran:**
  1. **AUROC p di task yang tidak terlihat rendah:** P2 0,56–0,59; calib P1 (task di luar train) 0,59. P1 test (task terlihat) 0,82. Sinyal sukses sebagian besar datang dari identitas task. Kriteria "AUROC jauh di atas 0,5" hanya terpenuhi di P1.
  2. **gpt-5-mini adalah agent ekstrem.** Median sisa biaya 142k token, dibanding ±900k di calib. τ, B, dan N yang dikalibrasi di agent lain tidak pernah terpicu (O-cost dan budget = 0%), dan ĉ overestimasi +480–600k. Ini masalah transfer skala biaya lintas agent (EK6), bukan bug: di calib sendiri, semua aturan memberi recall 0,90 dengan savings 11–49%.
  3. Recall uji tidak ada yang lebih dari 3 pp di bawah target. Over-attainment (0,97–1,00) sering terjadi.
- **Keputusan terbuka:** konfirmasi penyesuaian EK10. EK4, EK5, EK9, EK10, EK11, EK14, EK16 masih `USULAN`. Pilihan definisi saya sendiri: AUSC dan matched-recall memakai satu θ bersama untuk semua fold dalam satu skema (diagnostik); B3 memakai regresi linear pada log1p(C) + smearing; baseline identitas = `id_` + `beh_k`.
- **Tidak terverifikasi:** H1, H3, H4, dan B3 belum dijalankan pada fold penuh (hanya B1 dan B2 di tes kecil). Baseline learned baru dijalankan di tes kecil. Estimasi waktu hanya dari 3 fold.

## 2026-11-23 · Tambahan task 02: resume setelah interupsi

- Model stage sekarang bisa dilanjutkan setelah terputus:
  - `io.prepare_run_dir(..., resume=True)`: hanya melanjutkan kalau config sama persis (termasuk daftar fold dan `lgbm.yaml`).
  - Fold yang prediksinya sudah lengkap dilewati.
  - `preds` dan `manifest.json` ditulis atomik; manifest di-checkpoint setiap fold dan mencatat `resumed_at`.
  - Checksum data harus sama dengan saat run dimulai.
  - Rule stage menolak jalan kalau fold belum lengkap.
  - `experiments/dev_trial.py --resume`.
- Tes: `tests/test_resume.py` (5 tes). Total pytest: 56 lolos (112 s).
- Uji interupsi sungguhan `dev/2026-11-23_resume_check`: proses dimatikan 15 s setelah fold `P1:gpt-5-mini` selesai, lalu `--resume`. Fold P1 dilewati, P2 dihitung. File prediksi kedua fold dan `metrics.csv` identik dengan `dev/2026-11-15_trial2`.
- Aturan pemakaian ditulis di `.agents/conventions/workflow.md` ("Melanjutkan run yang terhenti").

## 2026-11-23 · Task 03: gerbang E0

- **Run:** `results/x0_gate/2026-11-23_gate/`, config `configs/x0_gate.yaml`. Semua 72 fold selesai (12 P1 + 60 P2).
  - Dijeda user setelah 33 fold, lalu dilanjutkan dengan `--resume` (39 fold sisanya).
  - Rule stage selesai dan `summary.md` ditulis. Ditambah `diag_fold_auroc.csv` (AUROC per fold).
  - Smoke test 2 fold: `x0_gate/2026-11-23_gate_smoke` (bukan hasil).
- **Run uji yang dievaluasi:** P1 5.088, P2 5.983. Run tidak usable dikeluarkan: 10 run punya step tapi tidak usable (dijumlah atas fold P1 + P2, `manifest.json`), ditambah run tanpa step yang memang tidak punya baris prediksi (P2: 6.000 − 5.983 = 17 total).
- **Savings@0,90 (token) / recall:**
  - P2: (a) 10,9% / 0,897; (b) 9,6% / 0,905; O-cost 49,6% / 0,878; budget step 20,3% / 0,882; budget token 21,6% / 0,879; O-outcome 40,4%.
  - P1: (a) 33,9% / 0,933; (b) 33,3% / 0,930; O-cost 41,7% / 0,934.
- **Δ = O-cost − (b), dengan CI bootstrap 95%:**
  - P2: 39,9 pp [36,2, 43,7] di ρ*=0,90; 31,9 pp [28,2, 35,4] di ρ*=0,95.
  - P1: 8,5 pp [4,8, 11,9] di ρ*=0,90; 1,5 pp [−2,0, 4,9] di ρ*=0,95.
  - b − a, P2 ρ*=0,90: −1,3 pp [−2,8, 0,6].
- **EK12 (USULAN):** P2 ρ*=0,90, Δ ≥ 3 pp → LANJUT secara mekanis.
- **Catatan wajib** (rincian di `summary.md`, "Catatan interpretasi"):
  - Di P2, Success Head hampir acak: AUROC per fold rata-rata 0,553, failure precision (a) 0,307 vs base rate gagal 0,285.
  - Δ hampir seluruhnya mengukur headroom informasi sisa biaya sebenarnya, bukan value rule dengan prediksi.
  - ĉ H2 di P2: MAE 833k, bias −556k token.
  - Budget cap tanpa learning mengalahkan (a)/(b) di P2.
  - P1 optimistis karena task uji terlihat saat training (AUROC per fold rata-rata 0,912).
- **Recall jauh dari target:**
  - P1 pooled terlalu tinggi (0,930–0,937 di ρ*=0,90).
  - P2 per agent di bawah target untuk agent mahal: deepseek O-cost 0,586 dan budget step 0,463; haiku O-cost 0,794; gemini-3-flash O-cost 0,760.
  - Dugaan: kalibrasi pooled pada skala biaya absolut yang berbeda antar agent (EK6).
- **Waktu:** model stage total 1,8 jam (median 83 s per fold, maks 193 s), RSS ≤ 1,11 GB.
- **Keputusan terbuka (untuk user/pembimbing):**
  1. Apakah gerbang dianggap lolos, mengingat Δ datang dari oracle biaya sementara p tidak berguna di P2?
  2. Apakah X2/X1 tetap jalan, atau Success Head untuk task yang tidak terlihat diperbaiki dulu? Kandidat perbaikan: fitur, target, dan regularisasi teks task.
  3. Normalisasi biaya per agent atau kalibrasi per skala (EK6) untuk recall per agent.
- **Tidak terverifikasi:** CI AUROC per fold tidak dihitung. Kesimpulan "p hampir acak di P2" bersandar pada rata-rata 60 fold kecil (masing-masing ±100 run).

## 2026-11-23 · Diagnostik gerbang E0 (permintaan user; bukan task bernomor)

- **Run:** `results/x0_diag/2026-11-23_diag/` (`experiments/x0_diag.py`), memakai prediksi gate `x0_gate/2026-11-23_gate`.
  - Bagian 1 melatih ulang Success Head di 60 fold P2 (±40 menit).
  - Smoke test: `x0_diag/2026-11-23_diag_smoke`.
- **Kode baru:** aturan `cost_only`, `ocost_only`, `ratio`, `ocost_ratio` di `rules.py` (+2 tes di `test_rules.py`). `decisions.md` tidak diubah.
- **AUROC p@50% P2** (mean 60 fold):
  - (i) semua grup: tuned 0,553, default 0,507;
  - (ii) tanpa task_: 0,645;
  - (iii)=(iv) beh_+cost_: tuned 0,645, default 0,635;
  - (v) logreg 6 fitur: 0,665.
- **Model gate:** median 7 ronde; top-15 gain semuanya `task_svd_*` (2 fold); SD p@50% di test 0,036; AUROC calib 0,539 vs test 0,553; overlap task calib–train = 0 di semua fold P2.
- **Savings@0,90 P2:** cost-only 12,6% (recall 0,936), rasio 10,9% (0,918), O-cost-only 49,5% (0,879), O-rasio 45,4% (0,877). Recall agent minimum O-cost-only 0,591 (deepseek).
- **Tidak terverifikasi:** CI untuk AUROC dan savings diagnostik; importance hanya di 2 fold.

## 2026-11-23 · Gerbang E0 ulang dengan beh_ + cost_ (EK7 direvisi, EK17)

- **Keputusan dicatat di `decisions.md` (dari user, DIKONFIRMASI):** EK7 direvisi (model utama Success Head, StackedSuccessHead, dan CostHead = `beh_` + `cost_`; `txt_`/`task_` hanya ablasi X3, `task_` untuk cost head diuji di X2). EK17: recall agent minimum wajib di setiap tabel savings.
- **Kode:** `pipeline.DEFAULT_CONFIG["feature_groups"] = ["beh_", "cost_"]`; `metrics.csv` memuat `recall_min_agent`; `configs/x0_gate.yaml` dikunci ke 4 grup supaya run lama tetap reproducible; config baru `configs/x0_gate_behcost.yaml`; `experiments/x0_gate.py` menulis summary generik (Δ1, Δ2, (b) − budget token, AUROC per fold @25/50/75%).
- **Run:** `results/x0_gate/2026-11-23_gate_behcost/` (72 fold). Run lama `2026-11-23_gate` tidak ditimpa. Smoke test: `x0_gate/2026-11-23_gate_behcost_smoke` (bukan hasil).
- **Savings@0,90 P2 (token) [CI] / recall pooled / recall agent minimum:**
  - (a) 18,8% [16,6, 21,2] / 0,905 / 0,757; (b) 18,3% [16,0, 20,6] / 0,906 / 0,737;
  - O-cost 49,5% [46,3, 52,6] / 0,875 / 0,574; O-cost-only 49,5% [46,3, 52,7] / 0,879 / 0,591;
  - budget step 20,3% / 0,882 / 0,463; budget token 21,6% [19,5, 23,8] / 0,879 / 0,591; O-outcome 40,4%.
  - Agent minimum selalu deepseek-3-2-high (kecuali O-outcome).
- **Selisih (pp, CI 95%):**
  - P2 0,90: Δ1 = 31,3 [29,2, 33,5]; Δ2 = −0,0 [−0,7, 0,6]; (b) − budget token = −3,4 [−4,9, −2,0].
  - P2 0,95: Δ1 = 27,9 [25,4, 30,5]; Δ2 = −0,0 [−0,9, 0,9]; (b) − budget token = −4,7 [−6,1, −3,4].
  - P1 0,90: Δ1 = 21,4 [19,4, 23,3]; Δ2 = 1,3 [0,7, 1,9]; (b) − budget token = 1,7 [0,9, 2,5].
- **AUROC p@25/50/75% (mean per fold):** P2 0,595 / 0,645 / 0,655; P1 0,612 / 0,658 / 0,671. Stacking menambah ≤ 0,005.
- **EK12 (USULAN), mekanis dari Δ1 P2 0,90:** 31,3 pp ≥ 3 → LANJUT. Keputusan di tangan user.
- **Catatan:** Δ2 ≈ 0 di P2, jadi gain O-cost atas (b) berasal dari informasi biaya total C, bukan dari p. (b) kalah dari budget token di P2. ĉ H2: MAE P2 820k, bias −393k token. O-outcome (40,4%) di bawah O-cost (49,5%) karena O-cost juga menghentikan run sukses yang mahal (recall 0,875).
- **Waktu:** 57 menit wall clock, median 40 s per fold, maks 135 s. pytest 58 lolos.
- **Keputusan terbuka:** (1) apakah gerbang dianggap lolos mengingat Δ2 ≈ 0 dan (b) < budget token di P2; (2) recall agent mahal (deepseek 0,574–0,591 di O-cost) → normalisasi biaya per agent (EK6)?
- **Tidak terverifikasi:** CI AUROC per fold tidak dihitung.

## 2026-11-24 · Task 04 (X2): Remaining-Cost Head

- **Keputusan dicatat di `decisions.md` (dari user, DIKONFIRMASI 2026-11-23):**
  - EK12: gate lolos untuk X2; X1 ditahan sampai diskusi dengan pembimbing.
  - EK13 direvisi: pilih head lewat Savings@0,90 cost-only absolut di validasi internal P2, dengan syarat recall agent minimum ≥ 0,85, seri diputus dengan MAE.
- **Kode:**
  - `rules.py`: aturan `co:`/`cr:`/`cn:` (cost-only absolut/relatif/ternormalisasi), dengan tes.
  - `text.py`: `TextFeaturizer(groups=...)`.
  - `pipeline._available` diperbarui.
  - Baru: `configs/x2_cost_head.yaml`, `experiments/x2_cost_head.py`.
- **Run:** `results/x2_cost_head/2026-11-23_x2/` (72 fold, 3,36 jam model stage, median 159 s per fold). Folder `2026-11-23_x2_smoke` (ID fold salah, gagal) dan `2026-11-23_x2_smoke2` adalah smoke test, bukan hasil.
- **Setup:**
  - 9 head: H1–H4, B1–B3 (`beh_`+`cost_`), H2_task, H3_task.
  - Aturan: cost-only dalam 3 skala, ditambah (d).
  - Pembanding: oracle O-cost-only dalam 3 skala, budget token, budget step.
  - p dan p_stack dipakai ulang dari `x0_gate/2026-11-23_gate_behcost`, dengan p_stack di-stack pada H2. ĉ H2 identik dengan gate (selisih 0).
- **MAE ĉ P2 (tok):**
  - H1 807k, H2 820k, H3 821k, H4 828k (bias −580k; coverage 80% hanya 0,61), B1 955k, B2 1,70M.
  - B3 meledak (≈3,5·10¹² token; P1 19,7M).
  - Spearman head ML ±0,55, B1 −0,06.
- **Savings@0,90 P2 cost-only absolut / recall agent minimum:**
  - H3 24,1% / 0,683; H1 20,9% / 0,689; H2 20,9% / 0,729; H4 20,1% / 0,760; H3_task 21,8% / 0,709; H2_task 13,0% / 0,846.
  - Budget token 21,6% / 0,591; O-cost-only 49,5% / 0,591.
  - (d) terbaik: H3 28,0% / 0,643.
- **(i)** Paling dekat ke oracle skala sama: H3 ternormalisasi, −22,9 pp [−25,7, −20,0]. Paling dekat ke O-cost-only absolut: H3 absolut, −25,5 pp.
- **(ii)** Tidak ada aturan berbasis head yang mengalahkan budget token di P2 dengan recall agent minimum ≥ 0,85, baik di ρ* 0,90 maupun 0,95.
- **(iii)** `task_` hanya membantu di P1 (+15 sampai +18 pp, MAE turun). Di P2 savings turun −2 sampai −8 pp, jadi gain di P1 adalah memorisasi task.
- **Validasi EK13:** tidak ada head yang memenuhi syarat (recall agent minimum maksimum 0,600, H3; deepseek). Usulan opsi di "Usulan revisi" `decisions.md`.
- **Keputusan terbuka:**
  - (1) Head untuk X1, karena EK13 tidak menghasilkan pilihan.
  - (2) Masalah recall deepseek: normalisasi biaya per agent (EK6)?
  - (3) X1 masih ditahan (EK12).
- **Tidak terverifikasi / catatan metode:**
  - Kalibrasi dan evaluasi validasi memakai baris yang sama (recall ≈ ρ menurut konstruksi).
  - Seri didefinisikan sebagai selisih ≤ 0,1 pp (pilihan agent).
  - (d) dengan head selain H2 memakai p_stack yang di-stack pada H2.
  - Tidak ada CI untuk metrik validasi.
- pytest 59 lolos.

## 2026-11-24 · Keputusan head X1 dan koreksi laporan X2

- **Keputusan user:** H3 (`beh_`+`cost_`) untuk X1, dicatat di EK13. X1 tetap ditahan (EK12). Task 05 tidak dimulai.
- **Koreksi entri Task 04 di atas (angka run tidak berubah, hanya pernyataan agent):**
  - "recall agent minimum maksimum 0,600, H3" salah: B2 0,679, B3 0,657, B1 0,636 (cost-only absolut @0,90). 0,600 hanya maksimum di antara head ML.
  - Gain `task_` di P1 "+15 sampai +18 pp" salah: 12,6–17,6 pp di semua skala (absolut 15,2–16,4). Di P2 rentangnya −1,0 sampai −7,9 pp; relatif CI memuat nol.
  - "jadi memorisasi task" adalah interpretasi, belum diuji langsung.
  - Opsi head memuat savings test P2 sebagai alasan; itu tidak sah menurut EK13. Pada validasi, H1–H4 hanya berbeda ≤ 0,9 pp (SD fold 2,6–3,5), dan H3 bukan yang tertinggi.
- **Belum dikerjakan:** p_stack gate di-stack pada H2; X1 dengan H3 memerlukan stacking ulang (task 05).

## 2026-11-24 · Clip B3 (X2) dan Task 05 (X1)

- **Keputusan user dicatat (`decisions.md`, DIKONFIRMASI):** EK13 final = H3 untuk X1 (H1–H4 setara ≤ 1 pp di validasi; tidak ada head atau oracle dengan recall agent minimum ≥ 0,85, kecuali B2 relatif dan B3-clip yang degenerate); EK13b (clip B3); EK17 direvisi (wajib dilaporkan, bukan syarat seleksi). EK12: user menginstruksikan X1 berjalan.
- **X2 ulang, hanya B3:** `results/x2_cost_head/2026-11-24_x2_b3clip/` (skrip `experiments/x2_b3_rerun.py`). Semua metrik non-B3 identik dengan `2026-11-23_x2`. MAE B3 P2 3,5·10¹² → 10,1 juta token, P1 19,7 → 0,99 juta. Clip tidak menyembuhkan B3: 39/60 fold P2 > 1% baris jenuh di batas atas, 29/60 > 90%. Penyebab di fold yang diperiksa: faktor smearing meledak. Usulan di "Usulan revisi".
- **Kode:** `src/caramel/curves.py` (kurva eksak, matched-recall dan AUSC dengan CI bootstrap), `tests/test_curves.py` (27 tes), `experiments/x1_main.py`, `configs/x1_main.yaml`, `CostHead` B3 clip.
- **Run X1:** `results/x1_main/2026-11-24_x1/` (72 fold, 52 menit model stage, rule stage 27 s). p identik dengan gate dan ĉ H3 identik dengan X2 (dicek di 2 fold). `2026-11-24_x1_smoke` bukan hasil.
- **d − b (pp) [CI], P2:** (i) 9,6 [7,4, 11,7] @0,90, 7,2 [5,3, 9,1] @0,95; (ii) 4,6 [2,5, 6,7], 3,1 [1,1, 5,0]; (iii) 4,1 [2,5, 5,8]. **P1:** (i) 5,4 [3,0, 7,8], 3,6 [1,4, 5,6]; (ii) 3,5 [1,4, 6,3], 4,1 [1,6, 6,5]; (iii) 4,1 [2,2, 6,2]. Tanda sama (positif) di ketiga cara; besarnya tidak, karena recall (d) di P2 lebih rendah dari (b) pada (i) (0,881 vs 0,909).
- **Gain lain P2 @0,90 (ii):** d − cost-only 1,5 [0,4, 2,3]; c − a 5,1 [3,2, 7,5]; b − a 0,7 [−0,3, 1,8]; d − budget token 5,1 [2,9, 7,2]; O-cost − O-cost-only −0,8 [−1,4, −0,1]; O-cost − d 20,5 [18,2, 23,3].
- **Recall agent minimum (d) P2:** @0,90 (i) 0,640 (deepseek), (ii) 0,763; target 0,90 tidak tercapai (pooled 0,881). 5 agent < 0,87 untuk (d), 2 untuk (b).
- **Cek:** H1, H2, H4 (prediksi X2) memberi d − b positif di P2 pada semua titik (`diag_head_sensitivity.csv`), jadi tanda tidak bergantung pada pilihan H3.
- **Keputusan terbuka:** (1) perbaikan B3 (smearing robust) atau keluarkan dari Tabel 2; (2) apakah (i) tetap angka utama mengingat recall (d) P2 tidak mencapai target; (3) RQ: klaim utama sebaiknya memakai (ii)/(iii)? (4) EK3–EK6, EK9–EK11, EK14, EK16 masih USULAN.
- **Tidak terverifikasi:** diskusi dengan pembimbing (EK12); CI tidak memuat variasi pelatihan; hanya satu fold jenuh B3 yang diperiksa penyebabnya.

## 2026-11-24 · B3 dikeluarkan dari tabel X2

- **Keputusan user:** B3 dikeluarkan dari Tabel 2 dan tabel X2 (EK13b final). Keputusan terbuka B3 pada entri sebelumnya selesai.
- **Run:** `results/x2_cost_head/2026-11-24_x2_nob3/` (turunan `2026-11-24_x2_b3clip`, skrip `experiments/x2_drop_head.py`, tanpa refit). Run lama tidak diubah. X1 tidak memakai B3, jadi tidak terpengaruh.
- Di tabel (i) X2, H3 tetap yang terdekat ke O-cost-only; jawaban (ii) dan (iii) tidak berubah. Tanpa B3, tidak ada head dengan recall agent minimum ≥ 0,85 di validasi P2 (cost-only absolut @0,90).

## 2026-11-24 · Task 06 (X3)

- **Run:** `results/x3_validity/2026-11-24_x3/` (R1–R5, S1–S3, A1–A4 sesuai EK18; P1 dan P2; ±4,1 jam; `summary.md`, `tables.md`, `diag_*.csv`). `2026-11-24_x3_smokeR` dan `2026-11-24_x3_smokeA` bukan hasil. Skrip: `experiments/x3_validity.py`, `experiments/x3_diag.py`.
- **Fitur biaya:** d − b P2 (ii) @0,90 tanpa `cost_` (A1) 5,5 [3,4, 7,6], hanya `cost_` (A2) 0,9 [−0,9, 2,0], X1 4,6 [2,5, 6,7]. Gain berasal dari ĉ di aturan, bukan dari grup `cost_` (H3 tetap memakai c_tok). Aturan (a) ≈ S2 (step + log biaya) di P2: −0,2 [−2,4, 1,6]; (d) − S2 5,1 [3,0, 7,2].
- **P1 − P2** (5.088 run yang sama, (ii) @0,90): X1 (d) −0,1 [−1,4, 1,3]; A3 (`txt_`) −1,9 [−3,5, −0,3]; A4 (`task_`) 18,9 [14,8, 21,9]; S1 30,6 [26,4, 34,9]. `task_` merugikan di P2 (AUROC p@50 0,528 vs 0,645).
- **Robustness P2 (ii) @0,90:** R1 4,5, R2 4,6, R5 4,5 [2,8, 6,7] (tidak berubah). USD: tanda positif, tetapi recall (d) gagal (R3 0,793, min 0,174; R4 0,828, min 0,432). Recall per agent vs harga: Spearman −0,83 sampai −0,96. d − b (i) USD bukan gain.
- **Temuan:** S3 tidak mengukur identitas agent di P2, karena agent uji P2 tidak ada di train (berbeda dari asumsi rencana X3). Dicatat di "Usulan revisi".
- **Diperbaiki:** catatan A1 di `tables.md` (angka tidak berubah); manifest root run ditulis setelah run selesai, dan skrip kini menulisnya sendiri.
- **Keputusan terbuka:** konversi USD (dipilih agent); S3 di Tabel 3; klaim RQ1 memakai (i) atau (ii)/(iii); EK3–EK6, EK9–EK11, EK14, EK16 masih USULAN.
- **Tidak terverifikasi:** tafsiran A2 dan A4 (tidak diuji terpisah); efek jumlah task train (425 vs 340) pada P1 − P2; selisih antar kondisi tanpa CI; seed tunggal.

## 2026-12-01 · Keputusan S3 (X3)

- **Keputusan user:** S3 (model identity) "tidak berlaku" di P1 dan P2 pada Tabel 3, karena agent uji tidak pernah ada di train pada kedua skema. Dicatat di `decisions.md` (X3, S3).
- `experiments/x3_validity.py` diubah; `tables.md` dibangun ulang dengan `--summary-only` dan `summary.md` X3 diperbarui. Angka lain tidak berubah; angka S3 tetap di `S/eval_*.csv`.
- **Keputusan terbuka yang tersisa:** konversi USD (dipilih agent); klaim RQ1 memakai (i) atau (ii)/(iii); EK3–EK6, EK9–EK11, EK14, EK16 masih USULAN.

## 2026-12-01 · Task 07 (X4) bagian A

- **Run:** `results/x4_deviation/2026-12-01_x4a/` (`labels.parquet` untuk 1.721 run gagal pool utama, `sample.csv`, config, manifest). Skrip `experiments/x4_annotation.py`. Detektor dijalankan pada trajektori lengkap tanpa step `after_final_submit` (hanya 1 step di run gagal).
- **Rate detektor (1.721 run gagal):** loop 0,314, error_streak 0,149, no_progress 0,813, other 0,130. Sampel 120 run (10 per agent, seed 20261102, hanya run usable): 0,300 / 0,142 / 0,808 / 0,133.
- **Lembar anotasi:** `annotation/x4_sheet.csv` (kolom `human_*` kosong, kolom `detector_*` di akhir untuk disembunyikan), `annotation/runs/*.md` (120 file; nama file = `run_id` dengan `::` diganti `__` karena Windows), `annotation/GUIDE.md`. Total 7.400 step, median 59 step per run, maksimum 199.
- **Catatan:** kolom observasi di file run memakai 300 karakter terakhir dari `obs_head + obs_tail` (teks penuh menurut D0 K16), karena `obs_tail` kosong untuk observasi pendek. Dua run awal skrip gagal atau keliru (nama file Windows, `obs_tail` kosong) dan output parsialnya dihapus sebelum ada anotasi.
- **Pengamatan (belum divalidasi):** no_progress menyala di 81% run gagal, jadi kemungkinan tidak membedakan; precision-nya diukur setelah anotasi.
- **TITIK HENTI:** user mengisi `annotation/x4_sheet.csv`. Agent tidak mengisi kolom `human_*`.
- **Tidak terverifikasi:** definisi di `GUIDE.md` sengaja konseptual (tanpa ambang detektor), dipilih agent; EK3 (seed) masih USULAN.

## 2026-12-01 · Task 07 (X4), desain EK19

- **Desain:** EK19 (DIKONFIRMASI): tanpa anotasi manual. `annotation/` dan `x4_deviation/2026-12-01_x4a` tidak dipakai (arsip). Entri LOG bagian A sebelumnya tidak lagi berlaku untuk analisis.
- **Run:** `results/x4_deviation/2026-12-01_x4/` (87 s; `summary.md`, `tables.md`, `run_measures.parquet`, `cross_cells.csv`, `stats_tests.csv`, `contrib_top.csv`, `contrib_share.csv`, `succ_stopped_agent.csv`, `examples.md`). `2026-12-01_x4_smoke` bukan hasil. Kode: `src/caramel/stopped.py`, `tests/test_stopped.py` (6 tes), `experiments/x4_stopped.py`. Prediksi dan stop step dari X1, tanpa refit; `p_stack` dibangun ulang dari model tersimpan identik (selisih 0,0).
- **Posisi berhenti P2 @0,90 (run gagal):** k/T (b) 0,65, (d) 0,34, cost-only 0,28, budget token 0,79. Run tanpa edit saat berhenti: (d) 55%, (b) 19%. Run sukses yang ikut dihentikan (d) mirip dengan run gagal yang dihentikan (k/T 0,34 vs 0,34; tanpa edit 52% vs 55%).
- **Sel silang P2 @0,90:** keduanya 198, hanya (d) 219, hanya (b) 165, tidak keduanya 1.124. Hanya (d) memotong 13,4% token gagal, hanya (b) 8,8%. Hanya (d) vs hanya (b): run lengkap lebih pendek (T 67 vs 81, r −0,28) dan lebih murah (1,71 vs 2,65 Mtok, r −0,36); flag heuristik, error streak, LimitsExceeded tidak berbeda bermakna; di titik berhenti, edit 0 vs 10 (r −0,76), k/T 0,38 vs 0,75 (r −0,72). 15 dari 30 besaran Holm < 0,05; arah utama sama di P2 0,95, P1 0,90, P1 0,95.
- **pred_contrib:** hanya (d) berhenti pada p' 0,621 vs 0,450 di hanya (b), dengan ĉ 2,61 vs 0,74 Mtok; fitur teratas p' di hanya (d) adalah `stack_c_hat`. ĉ H3 sendiri digerakkan terutama fitur `beh_` (pangsa 0,76–0,84).
- **Recall:** (d) menghentikan 126 dari 350 run sukses deepseek (b: 89). Run sukses deepseek median 78 step dan 1,65 Mtok, vs 40 step dan 0,61 Mtok untuk agent lain.
- **Keputusan terbuka:** tidak ada yang baru dari X4. Tetap terbuka: konversi USD; klaim RQ1 pakai (i) atau (ii)/(iii); EK3–EK6, EK9–EK11, EK14, EK16 USULAN.
- **Tidak terverifikasi:** besaran log adalah heuristik regex D0; uji memperlakukan run sebagai independen (run berbagi task dan agent); asosiasi, bukan kausal; `pred_contrib` hanya P2 @0,90.

## 2026-12-01 · Keputusan task 08 dan X3 R6

- **Keputusan user (DIKONFIRMASI, 2026-12-01), dicatat di `decisions.md`:** EK20 klaim utama RQ1 memakai (ii) matched-recall dan (iii) AUSC, (i) dilaporkan berdampingan dengan recall pooled dan per agent; EK21 konversi USD X3 tetap, dicatat sebagai keterbatasan; EK3–EK6, EK9–EK11, EK14, EK16 dikonfirmasi.
- **Run R6:** `results/x3_validity/2026-12-01_x3_r6/` (70 s; `summary.md`, `R6_{0,10,25}/eval_*.csv`, preds R6). Skrip `experiments/x3_r6_recal.py`. Tanpa melatih ulang: p, ĉ H3, p' untuk run `recal_pool` diprediksi dengan model X1 tersimpan (reproduksi pada baris test: selisih 0,0). τ/θ (b), (d), cost-only H3 dikalibrasi hanya pada 10 atau 25 run agent uji (seed EK3, 10 bersarang di 25), satuan token. R6_0 mereproduksi X1.
- **Hasil (i) P2 @0,90 (Savings / recall pooled / recall agent min):** X1 (d) 27,9 / 0,881 / 0,640 deepseek, d − b 9,6 [7,4, 11,7]; 10 run (d) 28,2 / 0,842 / 0,712 glm-5, d − b 9,1 [6,9, 11,1]; 25 run (d) 24,4 / 0,886 / 0,808 glm-5, (b) 16,7 / 0,899 / 0,868 sonnet, d − b 7,6 [5,6, 9,7]. P2 @0,95 25 run: d − b 1,5 [−0,2, 3,2]. P1 @0,90: 5,4 → 8,6 (10) → 3,2 (25); P1 @0,95 25 run: −0,1 [−1,8, 1,6].
- **Catatan:** 10 run memuat median 6 run sukses (3–9), sehingga ρ* 0,90 dan 0,95 memberi ambang dan hasil identik; recall agent minimum P1 (d) turun ke 0,513 (kimi-k2-5). 25 run (median 16,5 sukses) menaikkan recall agent minimum, dan d − b (i) mengecil saat recall (d) dan (b) setara.
- **Tidak terverifikasi:** satu sampel per fold (variasi sampling tidak diukur); varian kalibrasi gabungan (calib agent lain + run agent uji) tidak dijalankan.

## 2026-12-01 · Task 08 (paket hasil)

- **Output:** `notebooks/paper_figures.ipynb` (dibangun oleh `notebooks/build_paper_figures.py`, dieksekusi dari kernel bersih dengan `jupyter nbconvert --execute`), `results/paper/` (Tabel 1, 1b, 2, 3, 3b, 4a–4c sebagai csv + md; Figure 1 P1/P2, Figure 2), `results/RESULTS.md`, `results/X5_handoff.md`, `.agents/checklists/experiment-done.md` terisi.
- **Angka kunci (P2):** d − b (ii) 4,6 [2,5, 6,7] @0,90, 3,1 [1,1, 5,0] @0,95, (iii) 4,1 [2,5, 5,8]; (i) 9,6 [7,4, 11,7] dengan recall pooled (d) 0,881 vs (b) 0,909. O-cost − d (ii) @0,90 20,5 [18,2, 23,3]; (d) menutup 15–18% jarak O-cost − (b). RQ4 sesuai X4: (d) berhenti lebih awal (k/T 0,34 vs 0,65) dan memilih run berdasarkan ĉ besar; run sukses yang ikut dihentikan tidak bisa dibedakan dari run gagal dengan besaran log.
- **Checklist:** semua "ya" kecuali "pemilihan head X2 memakai validasi internal" = tidak (H3 dipilih user setelah melihat test P2, EK13); revisi `deviation_rules.yaml` tidak berlaku.
- **Pengecekan:** pytest 92 lolos; checksum data cocok (`verify_files()` lolos, digest sama dengan manifest kelima run final). Notebook memakai penulis markdown sendiri karena `tabulate` tidak terpasang.
- **Keputusan terbuka:** tidak ada EK berstatus USULAN. X5 ditunda; split dan data X5 butuh keputusan user (`results/X5_handoff.md`).
- **Tidak terverifikasi:** label Figure 2 untuk H1/H2 bertumpuk (angka tidak terpengaruh); Tabel 2 memakai angka X2 (`x2_nob3`), jadi (d) H3 di sana 28,0 vs 27,9 di X1 (run berbeda).
