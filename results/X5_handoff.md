# Catatan serah terima untuk X5 (transfer)

Ditulis 2026-12-01 (task 08). X5 ditunda (EK1; `.agents/context/experiment-plan.md` §X5): train di pool v2 utama, uji di entri Bash Only v1.x dan pool aux v2.4.2, zero-shot dan kalibrasi ulang 10/25/50 run; MedAgentBench sebagai pilot. Catatan ini mendaftar apa yang sudah ada dan apa yang perlu diubah. Belum ada kode X5 yang ditulis.

## Yang sudah tersimpan

| Item | Lokasi | Catatan |
|---|---|---|
| Model per fold X1 (72 fold: P1 12, P2 60) | `artifacts/models/x1_main/2026-11-24_x1/<fold_safe>/` | `success.txt` (p), `success_stack.txt` (p'), `cost_H3.txt` + `cost_H3_state.json` (`smear`) per fold; format LightGBM teks; total 244 MB. `artifacts/` boleh dihapus, jadi salin dulu kalau X5 bergantung pada model ini |
| Prediksi uji X1 | `results/x1_main/2026-11-24_x1/preds/<fold_safe>.parquet` | kolom p, c_hat, p_stack, kolom evaluasi |
| Config X1 | `results/x1_main/2026-11-24_x1/config.yaml` | dibaca lewat `pipeline.merge_config` |
| Fitur dasar | `artifacts/features/base.parquet` | `features.build_and_save`; hanya pool utama |
| Contoh prediksi ulang dengan model tersimpan | `experiments/x3_r6_recal.py::predict_rows` | membangun fitur seperti X1 (`collapse_rare_categories` di-fit pada baris train fold itu), memprediksi p, ĉ H3 (dengan `smear`), p' dari `stack_c_hat = log1p(ĉ)`. Reproduksi pada baris test X1: selisih 0,0 |
| Contoh kalibrasi ulang pada n run berlabel | `experiments/x3_r6_recal.py` (R6) | sampel n run per fold dengan seed EK3, ganti baris `calib`, evaluasi via `x3_validity.evaluate_condition` |

**Catatan penting.** Model X1 per fold dilatih tanpa agent uji fold itu (dan tanpa task uji di P2). Untuk X5, train yang wajar adalah seluruh pool utama (12 agent) dengan validasi internal per task. Model itu **belum ada**. `pipeline.run_model_stage` / `fit_predict_fold` bisa dipakai, tetapi butuh "fold" baru dengan semua run pool utama sebagai `train` (lihat bawah). Model per fold X1 bisa dipakai sebagai ensemble atau pembanding, tetapi tidak setara dengan model yang dilatih pada semua agent.

## Yang perlu diubah

| Bagian | File / fungsi | Perubahan |
|---|---|---|
| Filter pool | `src/caramel/__init__.py` (`MAIN_POOL`), `src/caramel/data.py` (`main_run_ids`, `load_runs(main_only=True)`, `load_steps(main_only=True)`) | Tambah jalur untuk pool aux `aux_v2_4_2` dan data v1.x. Default `main_only=True` harus tetap untuk X1–X4 |
| Fitur dasar | `src/caramel/features.py::build_base_features`, `build_and_save` | Saat ini hanya pool utama ke `base.parquet`. Bangun file fitur terpisah untuk data transfer, dengan aturan yang sama (`configs/deviation_rules.yaml`, kontrak fitur). Cek kategori `beh_last_error_type` yang tidak ada di train (dipetakan ke kategori jarang) |
| Split | `data/processed/splits.parquet`, `data.load_splits`, `pipeline.FoldData.frame` | Split X5 tidak ada di D0. Butuh keputusan user: definisi role `train` (semua pool utama), `calib` (run sumber atau target), `test` (data target). Aturan "jangan buat split baru" berlaku kecuali task X5 memintanya |
| Data v1.x | repo D0 (`../CARAMeL-data-audit`) | Perlu unduh dan audit ringan di repo D0 dulu (format log, versi scaffold, token per call, label). Repo ini tidak mengubah `data/processed/` |
| Normalisasi | EK6 | Varian yang memakai statistik `recal_pool` agent target (EK6 menyimpannya untuk X5) belum diimplementasi |
| Kalibrasi ulang 10/25/50 | pola `x3_r6_recal.py` | R6 menunjukkan 10 run tidak cukup (median 6 sukses; ρ* 0,90 dan 0,95 jatuh ke ambang yang sama). Pertimbangkan varian gabungan (calib sumber + run target) dan beberapa seed sampel |
| Harga | `data.load_prices`, `prices.csv` | Hanya jika X5 melaporkan USD. Biaya gemini-3-5-flash (pool aux) tidak diketahui (D0 §12) |
| Evaluasi | `src/caramel/evaluation.py`, `calibration.py`, `rules.py` | Tidak perlu diubah; semua bekerja pada frame prediksi dengan kolom `run_id`, `step`, `role`, `agent_id`, `instance_id`, `label`, `C_tok`, `c_tok`, `T`, p, c_hat, p_stack |
| MedAgentBench | – | Skema log, satuan biaya, dan fitur `beh_` berbeda dari SWE-bench; perlu ekstraktor fitur sendiri. Tidak ada kode yang bisa dipakai langsung selain heads, rules, calibration, evaluation |

## Pelajaran dari X1–X4 yang relevan untuk X5

- Kalibrasi lintas agent sudah gagal memenuhi recall untuk agent dengan run sukses yang panjang dan mahal (deepseek-3-2-high 0,640 untuk (d) P2 @0,90). Transfer ke scaffold lain kemungkinan memperbesar masalah ini; recall per agent wajib dilaporkan (EK17).
- Gain (d) − (b) berasal dari ĉ. Kualitas ĉ di data target adalah hal pertama yang perlu diukur (MAE, bias, Spearman seperti X2).
- Konversi USD dengan harga tercampur tidak transfer antar harga (EK21).
