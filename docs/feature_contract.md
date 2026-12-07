> Disalin dari repo D0 (`CARAMeL-data-audit/docs/feature_contract.md`) pada 14 November 2026. Di repo ini helper prefix ada di `src/caramel/prefix.py`. Angka 73 run di bawah mencakup pool aux; untuk pool utama dipakai 61 run (EK15, `data/reference/history_leak_candidates.csv`).

# Kontrak fitur (untuk modul fitur setelah D0)

Ditulis di task 04 (G8). Aturan ini mengikat setiap kode yang membangun fitur dari `data/processed/`. Pengujian kebocoran di D0 hanya mencakup level data; level fitur diuji ulang saat modul fitur dibuat.

## Aturan

1. **Kausal.** Fitur pada step k hanya boleh membaca step 1..k dari run yang sama: `steps.parquet`, `step_text/`, serta kolom run yang diketahui sebelum run dimulai (`agent_id`, `instance_id`, `repo`, `model_family`, `message_form`, `mini_version`). Kolom kumulatif yang boleh dipakai: `c_tok`, `c_usd`, `c_usd_nocache`, `n_format_errors_before`.
2. **Target dilarang sebagai fitur.** `C_tok`, `C_usd`, `C_usd_nocache` (sisa biaya setelah step k) dan semua total run (`n_steps`, `total_*`, `exit_status`, `is_complete`, `api_calls_gap`, `n_format_errors`, `n_trailing_format_errors`, `infra_error`) baru diketahui setelah run selesai.
3. **Label dilarang.** `label`, `label_source`, `label_missing`, dan semua isi `report.json`. Label hanya ada di `runs.parquet` dan hanya dipakai sebagai target Success Head.
4. **Data evaluasi SWE-bench dilarang.** Gold patch, `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`. Kolom-kolom ini tidak pernah disalin ke `data/processed/` (K17). `difficulty` di `tasks.parquet` hanya untuk EDA.
5. **Potong setelah submit terakhir.** Step dengan `after_final_submit = true` tidak masuk prefix. Pakai `src/prefix.py` (`trim_after_final_submit`, `prefix`).
6. **Identitas model.** `agent_id` / `model_id` hanya boleh dipakai di baseline identitas, bukan di model utama. Teks reasoning provider tidak disimpan (K22), jadi tidak bisa menjadi shortcut.
7. **Teks task adalah grup fitur terpisah.** `problem_statement` dan `hints_text` (`tasks.parquet`) diumpankan sebagai grup sendiri supaya ablasinya bisa diukur. Teks trajektori ada di `step_text/`.
8. **Biaya.** `cost_usd_*` memakai harga resmi per model (K23). `cost_logged_usd` adalah tagihan nyata. Keduanya boleh dipakai sebagai fitur kumulatif sampai step k (melalui `c_*`), tetapi tidak boleh dipakai sebagai sisa.
9. **Teks yang diredaksi.** Placeholder `<REDACTED:<jenis>>` adalah bagian dari teks; jangan coba memulihkan aslinya.

## Catatan dari pemindaian kebocoran D0 (task 04)

Agent kadang membaca riwayat git (`git show <commit>`). Pada 73 run, baris dari gold patch atau `test_patch` muncul di observasi dengan cara ini sebelum agent menulisnya sendiri (`data/interim/leakage_checks.csv`, `hit_cmd_class = git_history`). Ini perilaku runtime yang memang terlihat oleh monitor, jadi tidak dihapus. Analisis yang sensitif terhadap kebocoran sebaiknya menguji ulang hasil tanpa run tersebut.
